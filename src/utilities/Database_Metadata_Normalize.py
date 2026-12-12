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

"""Layer 3 — Normalization, 1-to-many disambiguation, and EFI-EST field schema.

Transforms raw UniProtKB, UniParc, and NCBI protein/taxonomy payloads into
clean, typed metadata columns whose names strictly satisfy EMAP-SSN's
``^[a-zA-Z0-9_\\-\\.]+$`` property-name grammar (ensuring lossless round-trips
with ``meta download`` / ``meta upload`` and bare CLI property commands).

This module makes no network calls and imports no Qt or VisPy modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

from utilities.Database_Identity import (
    NS_NONE,
    ResolvedIdentity,
    clean_protein_sequence,
    lookup_node_sequence,
)


# Every emitted column name must satisfy EMAP-SSN's strict metadata property regex.
VALID_PROPERTY_NAME_RE = re.compile(r"^[a-zA-Z0-9_\-\.]+$")

# UniProtKB REST API TSV fields requested for each logical group.
UNIPROT_CORE_FIELDS = (
    "accession",
    "reviewed",
    "protein_name",
    "gene_primary",
    "organism_name",
    "organism_id",
    "lineage",
    "length",
    "fragment",
    "annotation_score",
    "xref_proteomes",
    "ec",
    "xref_pfam",
)

UNIPROT_GROUP_EXTRA_FIELDS: dict[str, tuple[str, ...]] = {
    "core": (),
    "taxonomy": (),  # derived from lineage + organism_name + organism_id already in core
    "function": ("go_p", "go_f", "go_c", "cc_pathway", "cc_catalytic_activity", "xref_kegg", "rhea"),
    "domains": ("ft_domain", "xref_interpro", "xref_gene3d", "xref_supfam", "xref_prosite"),
    "structure": ("xref_pdb", "xref_alphafolddb", "uniparc_id"),
    "uniref": (),  # fetched via UniProt ID Mapping to=UniRef90 / to=UniRef50
    "provenance": (),
}


@dataclass(frozen=True)
class FieldGroupSpec:
    """One selectable group of metadata columns in the Fetch from DB dialog."""

    group_id: str
    label: str
    description: str
    default_enabled: bool
    columns: tuple[tuple[str, str], ...]  # (column_name, "text" | "number")


FIELD_GROUPS: tuple[FieldGroupSpec, ...] = (
    FieldGroupSpec(
        group_id="core",
        label="Core Identity & Taxonomy",
        description="Accession, Swiss-Prot/TrEMBL status, protein & gene name, organism, superkingdom, phylum, EC number, Pfam",
        default_enabled=True,
        columns=(
            ("DB_Accession", "text"),
            ("Reviewed", "text"),
            ("Protein_Name", "text"),
            ("Gene_Name", "text"),
            ("Organism", "text"),
            ("Superkingdom", "text"),
            ("Phylum", "text"),
            ("EC_Number", "text"),
            ("Pfam", "text"),
        ),
    ),
    FieldGroupSpec(
        group_id="taxonomy",
        label="Full Taxonomic Lineage",
        description="Kingdom, Class, Order, Family, Genus, Species, and NCBI Taxon ID",
        default_enabled=False,
        columns=(
            ("Kingdom", "text"),
            ("Class", "text"),
            ("Order", "text"),
            ("Family", "text"),
            ("Genus", "text"),
            ("Species", "text"),
            ("Taxon_ID", "text"),
        ),
    ),
    FieldGroupSpec(
        group_id="function",
        label="Function & Pathways",
        description="Gene Ontology (BP/MF/CC), pathways, catalytic activity, UniProt KEGG & Rhea cross-reference IDs",
        default_enabled=False,
        columns=(
            ("GO_BP", "text"),
            ("GO_MF", "text"),
            ("GO_CC", "text"),
            ("Pathway", "text"),
            ("Catalytic_Activity", "text"),
            ("KEGG_ID", "text"),
            ("Rhea_ID", "text"),
        ),
    ),
    FieldGroupSpec(
        group_id="domains",
        label="Domains & Families",
        description="Ordered domain architecture & count, plus InterPro, Gene3D, SUPERFAMILY, and PROSITE identifiers",
        default_enabled=False,
        columns=(
            ("Domain_Architecture", "text"),
            ("Domain_Count", "number"),
            ("InterPro", "text"),
            ("Gene3D", "text"),
            ("SUPERFAMILY", "text"),
            ("PROSITE", "text"),
        ),
    ),
    FieldGroupSpec(
        group_id="structure",
        label="Structure & Quality",
        description="PDB IDs, AlphaFold DB ID, Fragment flag, UniProt annotation score (1–5), UniParc UPI",
        default_enabled=False,
        columns=(
            ("PDB", "text"),
            ("AlphaFold", "text"),
            ("Fragment", "text"),
            ("Annotation_Score", "number"),
            ("UniParc_ID", "text"),
        ),
    ),
    FieldGroupSpec(
        group_id="uniref",
        label="UniRef Clusters",
        description="UniRef90 and UniRef50 sequence-identity cluster IDs",
        default_enabled=False,
        columns=(
            ("UniRef90", "text"),
            ("UniRef50", "text"),
        ),
    ),
    FieldGroupSpec(
        group_id="provenance",
        label="Match Provenance",
        description="How each node matched (header ID, UniParc MD5, NCBI fallback), length verification, and candidate hit count",
        default_enabled=True,
        columns=(
            ("DB_Match_Method", "text"),
            ("DB_Match_Status", "text"),
            ("DB_Hit_Count", "number"),
        ),
    ),
)

FIELD_GROUPS_BY_ID: dict[str, FieldGroupSpec] = {spec.group_id: spec for spec in FIELD_GROUPS}
DEFAULT_FIELD_GROUPS: tuple[str, ...] = tuple(
    spec.group_id for spec in FIELD_GROUPS if spec.default_enabled
)


def field_groups_metadata() -> list[dict[str, Any]]:
    """Serialize ``FIELD_GROUPS`` for the ``meta.html`` UI."""
    return [
        {
            "id": spec.group_id,
            "label": spec.label,
            "description": spec.description,
            "default_enabled": spec.default_enabled,
            "columns": [{"name": name, "type": col_type} for name, col_type in spec.columns],
        }
        for spec in FIELD_GROUPS
    ]


def validate_field_groups(selected_groups: Sequence[str] | None) -> list[str]:
    """Validate and deduplicate requested field group IDs in canonical order."""
    if not selected_groups:
        return list(DEFAULT_FIELD_GROUPS)
    requested = {str(g).strip() for g in selected_groups if str(g).strip()}
    unknown = sorted(requested - set(FIELD_GROUPS_BY_ID.keys()))
    if unknown:
        raise ValueError(f"Unknown metadata field group(s): {', '.join(unknown)}")
    ordered = [spec.group_id for spec in FIELD_GROUPS if spec.group_id in requested]
    if not ordered:
        raise ValueError("Select at least one metadata field group to fetch.")
    return ordered


def required_uniprot_fields(selected_groups: Sequence[str]) -> list[str]:
    """Return the deduplicated UniProtKB REST ``fields`` list needed for ``selected_groups``."""
    fields: list[str] = list(UNIPROT_CORE_FIELDS)
    seen = set(fields)
    for gid in selected_groups:
        for field_name in UNIPROT_GROUP_EXTRA_FIELDS.get(gid, ()):
            if field_name not in seen:
                seen.add(field_name)
                fields.append(field_name)
    return fields


def clean_semicolon_list(value: str | None) -> str:
    """Normalize semicolon-separated UniProt cross-references (strip trailing ';')."""
    if not value:
        return ""
    parts = [part.strip() for part in str(value).split(";") if part.strip()]
    return "; ".join(parts)


def clean_space_or_semicolon_list(value: str | None) -> str:
    """Normalize space- or semicolon-separated IDs (e.g. Rhea IDs) into ``; `` lists."""
    if not value:
        return ""
    parts = [part.strip() for part in re.split(r"[;\s]+", str(value)) if part.strip()]
    return "; ".join(parts)


# Matches one segment of UniProt's ``Taxonomic lineage`` TSV column:
#   "Eukaryota (domain)" or "Homo (genus)"
_LINEAGE_ITEM_RE = re.compile(r"^\s*(.+?)\s*\(([^()]+)\)\s*$")

# Ordered taxonomic ranks from root to species (used for lineage parsing and LCA).
TAXONOMY_RANKS: tuple[str, ...] = (
    "Superkingdom",
    "Kingdom",
    "Phylum",
    "Class",
    "Order",
    "Family",
    "Genus",
    "Species",
)

# Matches each DOMAIN feature block in UniProt's ``Domain [FT]`` TSV column:
#   DOMAIN 25..248; /note="Carbonic anhydrase"; /evidence="ECO:0000255"
_FT_DOMAIN_HEADER_RE = re.compile(
    r"(?:^|;\s*)DOMAIN\s+(?:[A-Za-z0-9_.\-]+:)?(?:[<>?]*(\d+)|\?)(?:\.\.[<>?]*(?:\d+|\?))?",
    re.IGNORECASE,
)
_FT_DOMAIN_NOTE_RE = re.compile(r'/note="([^"]+)"')


def parse_uniprot_domain_ft(ft_domain_text: str | None) -> list[str]:
    """Parse UniProt's ``Domain [FT]`` text into N->C start-ordered domain names."""
    if not ft_domain_text:
        return []
    text = str(ft_domain_text)
    matches = list(_FT_DOMAIN_HEADER_RE.finditer(text))
    if not matches:
        return []
    entries: list[tuple[int, int, str]] = []
    for idx, match in enumerate(matches):
        seg_start = match.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        segment = text[seg_start:seg_end]
        note_match = _FT_DOMAIN_NOTE_RE.search(segment)
        if not note_match:
            continue
        name = note_match.group(1).strip()
        if not name:
            continue
        start_pos = int(match.group(1)) if match.group(1) else 10**9
        entries.append((start_pos, idx, name))
    entries.sort(key=lambda item: (item[0], item[1]))
    return [name for _, _, name in entries]


def format_domain_architecture(domains: Sequence[str] | None) -> tuple[str, float]:
    """Format an ordered domain name list into ``(Domain_Architecture, Domain_Count)``."""
    cleaned = [str(d).strip() for d in (domains or ()) if str(d).strip()]
    if not cleaned:
        return "", float("nan")
    return " -> ".join(cleaned), float(len(cleaned))


def _extract_species_from_organism(organism: str) -> str:
    """Extract the clean binomial/scientific organism name before common-name parentheses."""
    text = str(organism or "").strip()
    if not text:
        return ""
    # Strip trailing common name like "Homo sapiens (Human)" -> "Homo sapiens"
    if "(" in text:
        head = text.split("(", 1)[0].strip()
        if head:
            return head
    return text


def parse_uniprot_lineage(lineage_text: str | None, organism_name: str = "") -> dict[str, str]:
    """Split UniProt's ``Taxonomic lineage`` string into discrete rank columns.

    Supports both modern NCBI/UniProt ``(domain)`` and legacy ``(superkingdom)``
    ranks so taxonomic filtering works reliably across UniProt releases.
    """
    ranks = {
        "Superkingdom": "",
        "Kingdom": "",
        "Phylum": "",
        "Class": "",
        "Order": "",
        "Family": "",
        "Genus": "",
        "Species": "",
    }
    if lineage_text:
        for segment in str(lineage_text).split(","):
            match = _LINEAGE_ITEM_RE.match(segment)
            if not match:
                continue
            taxon_name = match.group(1).strip()
            rank = match.group(2).strip().lower()
            if rank in ("superkingdom", "domain") and not ranks["Superkingdom"]:
                ranks["Superkingdom"] = taxon_name
            elif rank == "kingdom" and not ranks["Kingdom"]:
                ranks["Kingdom"] = taxon_name
            elif rank == "phylum" and not ranks["Phylum"]:
                ranks["Phylum"] = taxon_name
            elif rank == "class" and not ranks["Class"]:
                ranks["Class"] = taxon_name
            elif rank == "order" and not ranks["Order"]:
                ranks["Order"] = taxon_name
            elif rank == "family" and not ranks["Family"]:
                ranks["Family"] = taxon_name
            elif rank == "genus" and not ranks["Genus"]:
                ranks["Genus"] = taxon_name
            elif rank == "species" and not ranks["Species"]:
                ranks["Species"] = taxon_name

    if not ranks["Species"] and organism_name:
        ranks["Species"] = _extract_species_from_organism(organism_name)
    return ranks


def parse_ncbi_lineage_pairs(
    lineage_pairs: Sequence[tuple[str, str]] | None,
    organism_name: str = "",
) -> dict[str, str]:
    """Convert ``[(rank, scientific_name), ...]`` from NCBI Taxonomy XML into rank columns."""
    ranks = {
        "Superkingdom": "",
        "Kingdom": "",
        "Phylum": "",
        "Class": "",
        "Order": "",
        "Family": "",
        "Genus": "",
        "Species": "",
    }
    for rank_raw, name_raw in lineage_pairs or ():
        rank = str(rank_raw or "").strip().lower()
        name = str(name_raw or "").strip()
        if not name:
            continue
        if rank in ("superkingdom", "domain") and not ranks["Superkingdom"]:
            ranks["Superkingdom"] = name
        elif rank == "kingdom" and not ranks["Kingdom"]:
            ranks["Kingdom"] = name
        elif rank == "phylum" and not ranks["Phylum"]:
            ranks["Phylum"] = name
        elif rank == "class" and not ranks["Class"]:
            ranks["Class"] = name
        elif rank == "order" and not ranks["Order"]:
            ranks["Order"] = name
        elif rank == "family" and not ranks["Family"]:
            ranks["Family"] = name
        elif rank == "genus" and not ranks["Genus"]:
            ranks["Genus"] = name
        elif rank == "species" and not ranks["Species"]:
            ranks["Species"] = name

    if not ranks["Species"] and organism_name:
        ranks["Species"] = _extract_species_from_organism(organism_name)
    return ranks


def _parse_float(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        num = float(value)
        return num if math.isfinite(num) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _parse_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _uniprot_sort_key(record: Mapping[str, Any]) -> tuple[int, int, int, float, str]:
    """Deterministic tie-breaking key for 1-to-many UniProtKB candidate records.

    Lower tuple sorts first (higher priority):
    1. Swiss-Prot (``reviewed``) over TrEMBL (``unreviewed``)
    2. Annotated proteome membership (``Proteomes`` present)
    3. Full-length over fragment
    4. Higher UniProt annotation score (5 -> 1)
    5. Canonical accession lexicographical order
    """
    reviewed = str(record.get("Reviewed", "")).strip().lower() == "reviewed"
    has_proteome = bool(str(record.get("Proteomes", "")).strip())
    is_fragment = bool(str(record.get("Fragment", "")).strip())
    score = _parse_float(record.get("Annotation"))
    score_val = score if not math.isnan(score) else 0.0
    accession = str(record.get("Entry", "")).strip()
    return (
        0 if reviewed else 1,
        0 if has_proteome else 1,
        1 if is_fragment else 0,
        -score_val,
        accession,
    )


def select_best_uniprot_record(records: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Choose the single best representative UniProtKB record deterministically."""
    if not records:
        return None
    if len(records) == 1:
        return records[0]
    return min(records, key=_uniprot_sort_key)


def compute_lca_taxonomy(
    records: Sequence[Mapping[str, Any]],
    *,
    representative: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Compute Lowest Common Ancestor (LCA) taxonomy across multi-hit UniProt records.

    Walks ``TAXONOMY_RANKS`` from ``Superkingdom`` down to ``Species``, retaining
    each rank only while every candidate carrying a value at that rank agrees
    (case-insensitive). Once candidates diverge at rank R, rank R and all lower
    ranks are blanked out, ``Taxon_ID`` is cleared if >1 distinct non-empty taxon
    IDs exist, and ``Organism`` becomes ``"<deepest_consensus_rank> (LCA)"`` when
    candidates span >1 distinct organisms.
    """
    if not records:
        return {rank: "" for rank in TAXONOMY_RANKS} | {"Organism": "", "Taxon_ID": ""}

    rep = representative if representative is not None else select_best_uniprot_record(records)
    assert rep is not None
    rep_org = str(rep.get("Organism", "")).strip()
    rep_lineage = parse_uniprot_lineage(rep.get("Taxonomic lineage"), rep_org)
    rep_taxid = str(rep.get("Organism (ID)", "")).strip()

    if len(records) == 1:
        return {**rep_lineage, "Organism": rep_org, "Taxon_ID": rep_taxid}

    parsed_lineages: list[dict[str, str]] = []
    organisms: list[str] = []
    taxids: list[str] = []
    for rec in records:
        org = str(rec.get("Organism", "")).strip()
        organisms.append(org)
        parsed_lineages.append(parse_uniprot_lineage(rec.get("Taxonomic lineage"), org))
        taxids.append(str(rec.get("Organism (ID)", "")).strip())

    lca_ranks: dict[str, str] = {rank: "" for rank in TAXONOMY_RANKS}
    deepest_consensus = ""
    for rank in TAXONOMY_RANKS:
        non_empty = [lin[rank] for lin in parsed_lineages if lin.get(rank)]
        if not non_empty:
            continue
        distinct_lower = {val.lower() for val in non_empty}
        if len(distinct_lower) == 1:
            target_lower = next(iter(distinct_lower))
            rep_val = rep_lineage.get(rank, "")
            chosen = rep_val if (rep_val and rep_val.lower() == target_lower) else non_empty[0]
            lca_ranks[rank] = chosen
            deepest_consensus = chosen
        else:
            # Diverged at this rank; this rank and all lower ranks stay blank.
            break

    distinct_taxids = {tid for tid in taxids if tid}
    if len(distinct_taxids) > 1:
        lca_taxid = ""
    elif len(distinct_taxids) == 1:
        lca_taxid = next(iter(distinct_taxids))
    else:
        lca_taxid = ""

    distinct_raw_orgs = {org.lower() for org in organisms if org}
    distinct_base_orgs = {
        (_extract_species_from_organism(org) or org).lower()
        for org in organisms
        if org
    }
    multiple_organisms = (
        len(distinct_taxids) > 1
        or len(distinct_base_orgs) > 1
        or (not distinct_taxids and len(distinct_raw_orgs) > 1)
    )
    if multiple_organisms:
        lca_organism = f"{deepest_consensus} (LCA)" if deepest_consensus else "Root (LCA)"
    else:
        lca_organism = rep_org

    return {**lca_ranks, "Organism": lca_organism, "Taxon_ID": lca_taxid}


def evaluate_match_status(
    local_sequence: str,
    db_length: int | None,
    *,
    db_sequence: str = "",
    matched_via_md5: bool = False,
    crop_range: str = "",
) -> str:
    """Assess agreement between a node's local sequence and the fetched DB record."""
    if matched_via_md5:
        return "exact_seq"
    cleaned = clean_protein_sequence(local_sequence)
    cleaned_db = clean_protein_sequence(db_sequence) if db_sequence else ""
    if cleaned and cleaned_db:
        if cleaned == cleaned_db:
            return "exact_seq"
        if cleaned in cleaned_db:
            return "subsequence_match"
        return "id_match_seq_differs"
    if not cleaned or not db_length or db_length <= 0:
        return "id_only"
    local_len = len(cleaned)
    if local_len == db_length:
        return "id_match_same_len"
    if local_len < db_length and crop_range:
        return "cropped_domain"
    if local_len < db_length:
        return "id_match_shorter"
    return "id_match_len_differs"


def normalize_uniprot_record(
    record: Mapping[str, Any],
    *,
    uniref90: str = "",
    uniref50: str = "",
    lca_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Normalize one raw UniProtKB TSV row dict into EMAP-SSN column values."""
    reviewed_raw = str(record.get("Reviewed", "")).strip().lower()
    if reviewed_raw == "reviewed":
        reviewed = "Swiss-Prot"
    elif reviewed_raw == "unreviewed":
        reviewed = "TrEMBL"
    else:
        reviewed = str(record.get("Reviewed", "")).strip()

    if lca_candidates is not None and len(lca_candidates) > 1:
        tax = compute_lca_taxonomy(lca_candidates, representative=record)
        organism = tax["Organism"]
        lineage = tax
        taxon_id = tax["Taxon_ID"]
    else:
        organism = str(record.get("Organism", "")).strip()
        lineage = parse_uniprot_lineage(record.get("Taxonomic lineage"), organism)
        taxon_id = str(record.get("Organism (ID)", "")).strip()

    fragment_raw = str(record.get("Fragment", "")).strip()
    fragment = "Yes" if fragment_raw else "No"

    score = _parse_float(record.get("Annotation"))
    db_length = _parse_int(record.get("Length"))

    pfam_clean = clean_semicolon_list(record.get("Pfam"))
    ft_domains = parse_uniprot_domain_ft(record.get("Domain [FT]"))
    if ft_domains:
        domain_arch, domain_count = format_domain_architecture(ft_domains)
    else:
        pfam_parts = [p.strip() for p in pfam_clean.split(";") if p.strip()]
        domain_arch, domain_count = format_domain_architecture(pfam_parts)

    return {
        "DB_Accession": str(record.get("Entry", "")).strip(),
        "Reviewed": reviewed,
        "Protein_Name": str(record.get("Protein names", "")).strip(),
        "Gene_Name": str(record.get("Gene Names (primary)", "")).strip(),
        "Organism": organism,
        "Superkingdom": lineage["Superkingdom"],
        "Kingdom": lineage["Kingdom"],
        "Phylum": lineage["Phylum"],
        "Class": lineage["Class"],
        "Order": lineage["Order"],
        "Family": lineage["Family"],
        "Genus": lineage["Genus"],
        "Species": lineage["Species"],
        "Taxon_ID": taxon_id,
        "EC_Number": clean_semicolon_list(record.get("EC number")),
        "Pfam": pfam_clean,
        "Domain_Architecture": domain_arch,
        "Domain_Count": domain_count,
        "InterPro": clean_semicolon_list(record.get("InterPro")),
        "Gene3D": clean_semicolon_list(record.get("Gene3D")),
        "SUPERFAMILY": clean_semicolon_list(record.get("SUPFAM")),
        "PROSITE": clean_semicolon_list(record.get("PROSITE")),
        "GO_BP": clean_semicolon_list(record.get("Gene Ontology (biological process)")),
        "GO_MF": clean_semicolon_list(record.get("Gene Ontology (molecular function)")),
        "GO_CC": clean_semicolon_list(record.get("Gene Ontology (cellular component)")),
        "Pathway": str(record.get("Pathway", "")).strip(),
        "Catalytic_Activity": str(record.get("Catalytic activity", "")).strip(),
        "KEGG_ID": clean_semicolon_list(record.get("KEGG")),
        "Rhea_ID": clean_space_or_semicolon_list(record.get("Rhea ID")),
        "PDB": clean_semicolon_list(record.get("PDB")),
        "AlphaFold": clean_semicolon_list(record.get("AlphaFoldDB")),
        "Fragment": fragment,
        "Annotation_Score": score,
        "UniParc_ID": str(record.get("UniParc", "")).strip(),
        "UniRef90": str(uniref90 or "").strip(),
        "UniRef50": str(uniref50 or "").strip(),
        "_db_length": db_length,
        "_db_sequence": str(record.get("Sequence") or "").strip(),
    }


def _strip_ncbi_organism_bracket(title: str) -> str:
    """Remove trailing ``[Organism name]`` from an NCBI protein title for cleaner display."""
    text = str(title or "").strip()
    if text.endswith("]") and "[" in text:
        idx = text.rfind("[")
        head = text[:idx].strip()
        if head:
            return head
    return text


def _extract_ncbi_region_domains(regions: Sequence[Any] | None) -> list[str]:
    """Order parsed NCBI GenPept ``Region`` features by start coordinate into domain names."""
    if not regions:
        return []
    sortable: list[tuple[int, int, int, str]] = []
    for idx, region in enumerate(regions):
        if isinstance(region, Mapping):
            start = _parse_int(region.get("start"))
            end = _parse_int(region.get("end"))
            name = str(region.get("region_name") or region.get("name") or "").strip()
            if not name:
                note = str(region.get("note") or "").strip()
                if note:
                    name = note.split(";", 1)[0].strip()
            if not name:
                cdd_ids = region.get("cdd_ids") or ()
                if isinstance(cdd_ids, Sequence) and not isinstance(cdd_ids, (str, bytes)):
                    for cid in cdd_ids:
                        if str(cid).strip():
                            name = str(cid).strip()
                            break
            if name:
                sortable.append((
                    start if start is not None else 10**9,
                    end if end is not None else 10**9,
                    idx,
                    name,
                ))
        else:
            name = str(region or "").strip()
            if name:
                sortable.append((10**9, 10**9, idx, name))
    sortable.sort(key=lambda item: (item[0], item[1], item[2]))
    return [name for _, _, _, name in sortable]


def normalize_ncbi_record(
    record: Mapping[str, Any],
    *,
    lineage_pairs: Sequence[tuple[str, str]] | None = None,
    genpept: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize one NCBI Protein ``esummary`` entry (+ optional Taxonomy & GenPept XML)."""
    accession = str(record.get("accessionversion") or record.get("caption") or "").strip()
    organism = str(record.get("organism") or "").strip()
    title = _strip_ncbi_organism_bracket(str(record.get("title") or ""))
    taxid = str(record.get("taxid") or "").strip()
    if taxid == "0":
        taxid = ""
    lineage = parse_ncbi_lineage_pairs(lineage_pairs, organism)
    db_length = _parse_int(record.get("slen"))

    gene_name = ""
    ec_number = ""
    domain_arch = ""
    domain_count = float("nan")
    if isinstance(genpept, Mapping):
        gene_name = str(genpept.get("gene") or "").strip()
        raw_ecs = genpept.get("ec_numbers")
        if isinstance(raw_ecs, str):
            ec_number = clean_semicolon_list(raw_ecs)
        elif isinstance(raw_ecs, Sequence):
            ec_clean = list(dict.fromkeys(str(ec).strip() for ec in raw_ecs if str(ec).strip()))
            ec_number = "; ".join(ec_clean)
        region_domains = _extract_ncbi_region_domains(genpept.get("regions"))
        domain_arch, domain_count = format_domain_architecture(region_domains)

    return {
        "DB_Accession": accession,
        "Reviewed": "NCBI_RefSeq" if accession.startswith(("NP_", "WP_", "XP_", "YP_", "AP_")) else "NCBI_GenBank",
        "Protein_Name": title,
        "Gene_Name": gene_name,
        "Organism": organism,
        "Superkingdom": lineage["Superkingdom"],
        "Kingdom": lineage["Kingdom"],
        "Phylum": lineage["Phylum"],
        "Class": lineage["Class"],
        "Order": lineage["Order"],
        "Family": lineage["Family"],
        "Genus": lineage["Genus"],
        "Species": lineage["Species"],
        "Taxon_ID": taxid,
        "EC_Number": ec_number,
        "Pfam": "",
        "Domain_Architecture": domain_arch,
        "Domain_Count": domain_count,
        "InterPro": "",
        "Gene3D": "",
        "SUPERFAMILY": "",
        "PROSITE": "",
        "GO_BP": "",
        "GO_MF": "",
        "GO_CC": "",
        "Pathway": "",
        "Catalytic_Activity": "",
        "KEGG_ID": "",
        "Rhea_ID": "",
        "PDB": "",
        "AlphaFold": "",
        "Fragment": "",
        "Annotation_Score": float("nan"),
        "UniParc_ID": "",
        "UniRef90": "",
        "UniRef50": "",
        "_db_length": db_length,
    }


def normalize_uniparc_only_record(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a UniParc record that has no active UniProtKB cross-reference."""
    upi = str(entry.get("uniParcId") or "").strip()
    taxons = entry.get("commonTaxons") or []
    organism = ""
    if isinstance(taxons, list) and taxons:
        first = taxons[0]
        if isinstance(first, Mapping):
            organism = str(first.get("topLevel") or first.get("scientificName") or "").strip()
        else:
            organism = str(first).strip()
    seq_info = entry.get("sequence") or {}
    db_length = _parse_int(seq_info.get("length") if isinstance(seq_info, Mapping) else None)
    return {
        "DB_Accession": upi,
        "Reviewed": "UniParc_Only",
        "Protein_Name": "",
        "Gene_Name": "",
        "Organism": organism,
        "Superkingdom": "",
        "Kingdom": "",
        "Phylum": "",
        "Class": "",
        "Order": "",
        "Family": "",
        "Genus": "",
        "Species": _extract_species_from_organism(organism),
        "Taxon_ID": "",
        "EC_Number": "",
        "Pfam": "",
        "Domain_Architecture": "",
        "Domain_Count": float("nan"),
        "InterPro": "",
        "Gene3D": "",
        "SUPERFAMILY": "",
        "PROSITE": "",
        "GO_BP": "",
        "GO_MF": "",
        "GO_CC": "",
        "Pathway": "",
        "Catalytic_Activity": "",
        "KEGG_ID": "",
        "Rhea_ID": "",
        "PDB": "",
        "AlphaFold": "",
        "Fragment": "",
        "Annotation_Score": float("nan"),
        "UniParc_ID": upi,
        "UniRef90": "",
        "UniRef50": "",
        "_db_length": db_length,
    }


def build_normalized_columns(
    identities: Sequence[ResolvedIdentity],
    node_matches: Mapping[int, Mapping[str, Any]],
    selected_groups: Sequence[str],
    *,
    full_headers: Sequence[str] | None = None,
    sequences_map: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Assemble sparse per-column update dicts ready for ``Metadata_Core.apply_metadata_columns``.

    Each entry in ``node_matches[node_idx]`` is expected to contain:
      - ``"record"``: normalized dict from ``normalize_*_record`` (or ``None`` if unmatched)
      - ``"match_method"``: provenance string (e.g. ``"uniprot_id"``, ``"uniparc_md5"``,
        ``"refseq_via_uniprot"``, ``"ncbi_esummary"``, ``"unmatched"``)
      - ``"hit_count"``: integer number of database candidate hits (0 if unmatched)
      - ``"matched_via_md5"``: bool indicating exact sequence MD5 match

    Returns ``{col_name: {"type": "text"|"number", "values": {node_idx: val}}}``.
    """
    ordered_groups = validate_field_groups(selected_groups)
    col_specs: list[tuple[str, str]] = []
    seen_cols: set[str] = set()
    for gid in ordered_groups:
        for col_name, col_type in FIELD_GROUPS_BY_ID[gid].columns:
            if col_name not in seen_cols:
                seen_cols.add(col_name)
                col_specs.append((col_name, col_type))

    columns: dict[str, dict[str, Any]] = {
        col_name: {"type": col_type, "values": {}}
        for col_name, col_type in col_specs
    }

    for ident in identities:
        node_idx = ident.node_idx
        match_info = node_matches.get(node_idx) or {}
        record = match_info.get("record")
        method = str(match_info.get("match_method") or ("unmatched" if record is None else "matched"))
        hit_count = int(match_info.get("hit_count") or (1 if record is not None else 0))
        via_md5 = bool(match_info.get("matched_via_md5", False))

        local_seq = ""
        if full_headers is not None and sequences_map:
            local_seq = lookup_node_sequence(str(full_headers[node_idx]), sequences_map)

        status_override = str(match_info.get("match_status") or "").strip()
        if record is None:
            match_status = "unmatched"
        elif status_override:
            match_status = status_override
        else:
            match_status = evaluate_match_status(
                local_seq,
                record.get("_db_length"),
                db_sequence=str(record.get("_db_sequence") or ""),
                matched_via_md5=via_md5,
                crop_range=ident.crop_range,
            )

        for col_name, col_type in col_specs:
            if col_name == "DB_Match_Method":
                columns[col_name]["values"][node_idx] = method
                continue
            if col_name == "DB_Match_Status":
                columns[col_name]["values"][node_idx] = match_status
                continue
            if col_name == "DB_Hit_Count":
                columns[col_name]["values"][node_idx] = float(hit_count)
                continue
            if record is None:
                continue
            val = record.get(col_name)
            if col_type == "number":
                num = _parse_float(val)
                if not math.isnan(num):
                    columns[col_name]["values"][node_idx] = num
            else:
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    continue
                text = str(val).strip()
                if text:
                    columns[col_name]["values"][node_idx] = text

    return columns
