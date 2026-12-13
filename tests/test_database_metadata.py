# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for 4-layer Database Metadata Enrichment in the Meta web server."""

from __future__ import annotations

import ast
import gzip
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for folder in (SRC, ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from Metadata_Core import (  # noqa: E402
    RESERVED_METADATA_COLUMN_NAMES,
    apply_metadata_columns,
    download_metadata,
    upload_metadata,
)
from utilities.Database_Identity import (  # noqa: E402
    NS_GENBANK,
    NS_NONE,
    NS_PDB,
    NS_REFSEQ,
    NS_UNIPARC,
    NS_UNIPARC_MD5,
    NS_UNIPROT,
    build_identity_preview,
    parse_identifier,
    resolve_node_identities,
    sequence_md5,
    strip_crop_suffix,
)
from utilities.BLAST_Executables import BlastError, BlastExecutables  # noqa: E402
from utilities.Database_Metadata_Client import (  # noqa: E402
    DEFAULT_HTTP_TIMEOUT_S,
    DEFAULT_STREAM_HTTP_TIMEOUT_S,
    MetadataCache,
    NcbiProteinProvider,
    PoliteHttpClient,
    UNIPARC_LCA_MAX_ACCESSIONS_PER_ENTRY,
    UNIPARC_MAX_ACCESSIONS_PER_ENTRY,
    UNIPROT_ALL_FIELDS,
    UNIPROT_EXTERNAL_CHUNK_SIZE,
    UNIPROT_IDMAP_CHUNK_SIZE,
    UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE,
    UniParcChecksumProvider,
    UniProtIdMappingProvider,
    fetch_database_metadata,
    parse_gbseq_xml,
    resolve_local_blast_db_input,
    select_uniparc_uniprot_accessions,
    uniprot_chunk_size,
)
from utilities.Database_Metadata_Normalize import (  # noqa: E402
    FIELD_GROUPS,
    VALID_PROPERTY_NAME_RE,
    compute_lca_taxonomy,
    evaluate_match_status,
    normalize_ncbi_record,
    normalize_uniprot_record,
    parse_ncbi_lineage_pairs,
    parse_uniprot_domain_ft,
    parse_uniprot_lineage,
    select_best_uniprot_record,
)
from utilities.Job_Cancellation import JobCancelled, JobHandle  # noqa: E402


class _FakeHttpResponse:
    """Minimal context-manager HTTP response for mocked urllib openers."""

    def __init__(self, body: bytes, *, status: int = 200, headers: dict[str, str] | None = None):
        self._body = body
        self.status = status
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeDatabaseApi:
    """Deterministic in-memory mock of UniProtKB ID Mapping, UniParc, and NCBI E-utilities."""

    def __init__(self):
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []
        self.requests: list[tuple[str, str, str]] = []
        self._jobs: dict[str, dict] = {}
        self._job_counter = 0

        # Canonical UniProt TSV rows keyed by (from_db, query_id)
        self.uniprot_rows: dict[tuple[str, str], list[dict[str, str]]] = {}
        # UniParc JSON entries keyed by uppercase MD5
        self.uniparc_entries: dict[str, dict] = {}
        # UniRef mappings keyed by (level, accession) -> cluster_id
        self.uniref_map: dict[tuple[str, str], str] = {}
        # NCBI esummary entries keyed by accession -> dict
        self.ncbi_proteins: dict[str, dict] = {}
        # NCBI GenPept GBSeq XML snippets keyed by accession -> raw <GBSeq>...</GBSeq> string
        self.ncbi_genpept_xml: dict[str, str] = {}
        # NCBI taxonomy XML nodes keyed by taxid -> (sci_name, own_rank, [(rank, name), ...])
        self.ncbi_taxonomy: dict[str, tuple[str, str, list[tuple[str, str]]]] = {}

        # Optional error/throttle injection
        self.transient_429_remaining = 0
        self.fail_ncbi_efetch_protein = False
        self.delay_s = 0.0

    def opener(self, request, timeout=15.0):
        url = request.full_url
        method = "POST" if request.data is not None else "GET"
        body_text = request.data.decode("utf-8", errors="replace") if request.data else ""
        with self._lock:
            self.calls.append((method, url))
            self.requests.append((method, url, body_text))
            should_429 = False
            if self.transient_429_remaining > 0:
                self.transient_429_remaining -= 1
                should_429 = True
        if self.delay_s > 0:
            time.sleep(self.delay_s)

        if should_429:
            raise urllib.error.HTTPError(
                url, 429, "Too Many Requests", {"Retry-After": "0.01"}, io.BytesIO(b"rate limited")
            )

        parsed = urllib.parse.urlsplit(url)
        path = parsed.path

        # 1. UniProt ID Mapping: submit job
        if path == "/idmapping/run":
            form = urllib.parse.parse_qs(request.data.decode("utf-8"))
            from_db = form["from"][0]
            to_db = form["to"][0]
            ids = [x.strip() for x in form["ids"][0].split(",") if x.strip()]
            with self._lock:
                self._job_counter += 1
                jid = f"job{self._job_counter}"
                self._jobs[jid] = {"from": from_db, "to": to_db, "ids": ids, "polls": 0}
            return _FakeHttpResponse(json.dumps({"jobId": jid}).encode("utf-8"))

        # 2. UniProt ID Mapping: status (first poll RUNNING, second poll 303 redirect)
        if path.startswith("/idmapping/status/"):
            jid = path.rsplit("/", 1)[-1]
            with self._lock:
                info = self._jobs[jid]
                info["polls"] += 1
                polls = info["polls"]
                to_db = info["to"]
            if polls == 1:
                return _FakeHttpResponse(json.dumps({"jobStatus": "RUNNING"}).encode("utf-8"))
            if to_db == "UniProtKB":
                loc = f"https://rest.uniprot.org/idmapping/uniprotkb/results/{jid}"
            else:
                loc = f"https://rest.uniprot.org/idmapping/uniref/results/{jid}"
            raise urllib.error.HTTPError(
                url, 303, "See Other", {"Location": loc}, io.BytesIO(b"")
            )

        # 3. UniProtKB streamed TSV results (gzipped!)
        if path.startswith("/idmapping/uniprotkb/results/stream/"):
            jid = path.rsplit("/", 1)[-1]
            with self._lock:
                info = dict(self._jobs[jid])
            qs = urllib.parse.parse_qs(parsed.query)
            req_fields = [f.strip() for f in qs.get("fields", [""])[0].split(",") if f.strip()]
            cols = [
                "From", "Entry", "Reviewed", "Protein names", "Gene Names (primary)",
                "Organism", "Organism (ID)", "Taxonomic lineage", "Length", "Fragment",
                "Annotation", "Proteomes", "EC number", "Pfam", "Domain [FT]",
                "InterPro", "Gene3D", "SUPFAM", "PROSITE",
                "Gene Ontology (biological process)", "Gene Ontology (molecular function)",
                "Gene Ontology (cellular component)", "Pathway", "Catalytic activity",
                "KEGG", "Rhea ID", "PDB", "AlphaFoldDB", "UniParc",
            ]
            if "sequence" in req_fields:
                cols.append("Sequence")
            lines = ["\t".join(cols)]
            for qid in info["ids"]:
                for row in self.uniprot_rows.get((info["from"], qid), ()):
                    out_row = {"From": qid, **row}
                    lines.append("\t".join(str(out_row.get(c, "")) for c in cols))
            gz = gzip.compress("\n".join(lines).encode("utf-8"))
            return _FakeHttpResponse(gz, headers={"Content-Encoding": "gzip"})

        # 4. UniRef streamed TSV results
        if path.startswith("/idmapping/uniref/results/stream/"):
            jid = path.rsplit("/", 1)[-1]
            with self._lock:
                info = dict(self._jobs[jid])
            lines = ["From\tCluster ID"]
            for qid in info["ids"]:
                cid = self.uniref_map.get((info["to"], qid), "")
                if cid:
                    lines.append(f"{qid}\t{cid}")
            return _FakeHttpResponse("\n".join(lines).encode("utf-8"))

        # 5. UniParc MD5 checksum search (double-gzipped, matching live UniProt CDN behavior!)
        if path == "/uniparc/search":
            qs = urllib.parse.parse_qs(parsed.query)
            qexpr = qs.get("query", [""])[0]
            md5s = [tok.split(":", 1)[1].strip().upper() for tok in qexpr.split(" OR ") if ":" in tok]
            results = [self.uniparc_entries[m] for m in md5s if m in self.uniparc_entries]
            raw_json = json.dumps({"results": results}).encode("utf-8")
            double_gz = gzip.compress(gzip.compress(raw_json))
            return _FakeHttpResponse(double_gz, headers={"Content-Encoding": "gzip"})

        # 6. NCBI E-utilities esummary
        if path.endswith("/esummary.fcgi"):
            form = urllib.parse.parse_qs(request.data.decode("utf-8"))
            ids = [x.strip() for x in form["id"][0].split(",") if x.strip()]
            result = {"uids": []}
            for i, acc in enumerate(ids, 1):
                entry = self.ncbi_proteins.get(acc)
                if entry is not None:
                    uid = str(10000 + i)
                    result["uids"].append(uid)
                    result[uid] = entry
            return _FakeHttpResponse(json.dumps({"result": result}).encode("utf-8"))

        # 7. NCBI efetch XML (both db=protein GBSeq XML and db=taxonomy TaxaSet XML)
        if path.endswith("/efetch.fcgi"):
            form = urllib.parse.parse_qs(request.data.decode("utf-8"))
            db_name = (form.get("db") or ["taxonomy"])[0]
            ids = [x.strip() for x in form["id"][0].split(",") if x.strip()]
            if db_name == "protein":
                if self.fail_ncbi_efetch_protein:
                    raise urllib.error.HTTPError(
                        url, 500, "Internal Server Error", {}, io.BytesIO(b"ncbi efetch error")
                    )
                parts = [
                    '<?xml version="1.0" encoding="UTF-8"?>',
                    '<!DOCTYPE GBSet PUBLIC "-//NCBI//NCBI GBSeq/EN" "https://www.ncbi.nlm.nih.gov/dtd/NCBI_GBSeq.dtd">',
                    "<GBSet>",
                ]
                for acc in ids:
                    snippet = self.ncbi_genpept_xml.get(acc)
                    if snippet:
                        parts.append(snippet)
                parts.append("</GBSet>")
                return _FakeHttpResponse("".join(parts).encode("utf-8"))

            parts = ["<?xml version='1.0' encoding='UTF-8'?><TaxaSet>"]
            for tid in ids:
                if tid in self.ncbi_taxonomy:
                    sci, own_rank, lineage = self.ncbi_taxonomy[tid]
                    lin_xml = "".join(
                        f"<Taxon><Rank>{rk}</Rank><ScientificName>{nm}</ScientificName></Taxon>"
                        for rk, nm in lineage
                    )
                    parts.append(
                        f"<Taxon><TaxId>{tid}</TaxId><ScientificName>{sci}</ScientificName>"
                        f"<Rank>{own_rank}</Rank><LineageEx>{lin_xml}</LineageEx></Taxon>"
                    )
            parts.append("</TaxaSet>")
            return _FakeHttpResponse("".join(parts).encode("utf-8"))

        raise AssertionError(f"Unexpected mock HTTP call: {method} {url}")


class DatabaseIdentityTests(unittest.TestCase):
    def test_parses_all_standard_and_cropped_header_formats(self):
        cases = [
            ("sp|P00918|CAH2_HUMAN Carbonic anhydrase 2", NS_UNIPROT, "P00918", ""),
            ("tr|A0A0B4J2F0|A0A0B4J2F0_HUMAN Uncharacterized", NS_UNIPROT, "A0A0B4J2F0", ""),
            ("P00918-2", NS_UNIPROT, "P00918", ""),
            ("P00918.3", NS_UNIPROT, "P00918", ""),
            ("P00918/15-245", NS_UNIPROT, "P00918", "15-245"),
            ("sp|P00918|CAH2_HUMAN_15-245", NS_UNIPROT, "P00918", "15-245"),
            ("UniRef90_P00918 Cluster rep", NS_UNIPROT, "P00918", ""),
            ("UniRef50_UPI0000110BA2", NS_UNIPARC, "UPI0000110BA2", ""),
            ("UPI0000110BA2", NS_UNIPARC, "UPI0000110BA2", ""),
            ("NP_000058.1 carbonic anhydrase 2 [Homo sapiens]", NS_REFSEQ, "NP_000058.1", ""),
            ("WP_012345678.1 hypothetical protein", NS_REFSEQ, "WP_012345678.1", ""),
            ("gi|4557395|ref|NP_000058.1| description", NS_REFSEQ, "NP_000058.1", ""),
            ("NP_000058.1:10-200", NS_REFSEQ, "NP_000058.1", "10-200"),
            ("CAA12345.1 some enzyme", NS_GENBANK, "CAA12345.1", ""),
            ("gb|AAF12345.1| some enzyme", NS_GENBANK, "AAF12345.1", ""),
            ("1CA2_A chain A", NS_PDB, "1CA2", ""),
            ("pdb|1CA2|A", NS_PDB, "1CA2", ""),
            ("MyCustomLabSeq_001", NS_NONE, "", ""),
        ]
        for header, exp_ns, exp_id, exp_crop in cases:
            with self.subTest(header=header):
                ns, qid, _src, _conf, crop = parse_identifier(header)
                self.assertEqual((ns, qid, crop), (exp_ns, exp_id, exp_crop))

    def test_crop_suffix_does_not_corrupt_refseq_or_isoforms(self):
        self.assertEqual(strip_crop_suffix("WP_012345678.1"), ("WP_012345678.1", ""))
        self.assertEqual(strip_crop_suffix("P00918-2"), ("P00918-2", ""))
        self.assertEqual(strip_crop_suffix("P00918/10-120"), ("P00918", "10-120"))
        self.assertEqual(strip_crop_suffix("P00918_10-120"), ("P00918", "10-120"))

    def test_sequence_md5_strips_gaps_whitespace_and_stops(self):
        h1 = sequence_md5("MSHHWGYGKH")
        h2 = sequence_md5(" mshh-wgyg.kh*\n")
        self.assertEqual(len(h1), 32)
        self.assertEqual(h1, h2)
        self.assertEqual(sequence_md5(" --- * "), "")

    def test_all_five_resolution_modes_and_preview(self):
        headers = [
            "sp|P00918|CAH2_HUMAN",
            "MyCustomSeq_001",
            "ProjectX__Q9Y261__rep2",
        ]
        seqs = {
            "sp|P00918|CAH2_HUMAN": "MSHHWGYGKH",
            "MyCustomSeq_001": "MKTLLLTLVV",
            "ProjectX__Q9Y261__rep2": "MGLSDGEWQL",
        }
        metadata = {"Custom_AC": {"type": "text", "values": np.array(["P00918", "Q9Y261", ""], dtype=object)}}

        # 1. Auto: header ID + MD5 rescue for custom header
        auto = resolve_node_identities(headers, sequences_map=seqs, mode="auto")
        self.assertEqual(auto[0].db_namespace, NS_UNIPROT)
        self.assertEqual(auto[0].fallback_md5, sequence_md5(seqs[headers[0]]))
        self.assertEqual(auto[1].db_namespace, NS_UNIPARC_MD5)
        self.assertEqual(auto[1].query_id, sequence_md5(seqs[headers[1]]))

        # 2. Sequence-first: ignores headers, preserves header fallback
        seq_first = resolve_node_identities(headers, sequences_map=seqs, mode="sequence_first")
        self.assertEqual(seq_first[0].db_namespace, NS_UNIPARC_MD5)
        self.assertEqual(seq_first[0].fallback_header_namespace, NS_UNIPROT)
        self.assertEqual(seq_first[0].fallback_header_id, "P00918")

        # 3. Header-only: never computes MD5s
        hdr_only = resolve_node_identities(headers, sequences_map=seqs, mode="header_only")
        self.assertEqual(hdr_only[0].fallback_md5, "")
        self.assertEqual(hdr_only[1].db_namespace, NS_NONE)

        # 4. Column override
        col_mode = resolve_node_identities(headers, metadata=metadata, mode="column", column_name="Custom_AC")
        self.assertEqual([c.query_id for c in col_mode], ["P00918", "Q9Y261", ""])

        # 5. Custom delimiter & regex
        custom_delim = resolve_node_identities(
            headers, mode="custom", custom_delimiter="__", custom_token_index=1
        )
        self.assertEqual(custom_delim[2].db_namespace, NS_UNIPROT)
        self.assertEqual(custom_delim[2].query_id, "Q9Y261")

        custom_re = resolve_node_identities(
            headers, mode="custom", custom_regex=r"__([A-Z0-9]{6})__"
        )
        self.assertEqual(custom_re[2].query_id, "Q9Y261")

        with self.assertRaises(ValueError):
            resolve_node_identities(headers, mode="custom", custom_regex="[invalid")

        preview = build_identity_preview(headers, auto, sequences_map=seqs, cached_count=1)
        self.assertEqual(preview["total_target_nodes"], 3)
        self.assertEqual(preview["resolvable_nodes"], 3)
        self.assertEqual(preview["cached_queries"], 1)
        self.assertEqual(len(preview["samples"]), 3)


class DatabaseNormalizeTests(unittest.TestCase):
    def test_every_emitted_column_name_satisfies_emapssn_grammar(self):
        seen = set()
        for spec in FIELD_GROUPS:
            for col_name, col_type in spec.columns:
                self.assertIn(col_type, ("text", "number"))
                self.assertRegex(col_name, VALID_PROPERTY_NAME_RE, f"Illegal column name: {col_name}")
                self.assertNotIn(col_name, RESERVED_METADATA_COLUMN_NAMES)
                self.assertNotIn(col_name, seen)
                seen.add(col_name)

    def test_lineage_parser_handles_both_domain_and_superkingdom(self):
        modern = (
            "cellular organisms (no rank), Eukaryota (domain), Metazoa (kingdom), "
            "Chordata (phylum), Mammalia (class), Primates (order), Hominidae (family), Homo (genus)"
        )
        parsed = parse_uniprot_lineage(modern, "Homo sapiens (Human)")
        self.assertEqual(parsed["Superkingdom"], "Eukaryota")
        self.assertEqual(parsed["Kingdom"], "Metazoa")
        self.assertEqual(parsed["Phylum"], "Chordata")
        self.assertEqual(parsed["Genus"], "Homo")
        self.assertEqual(parsed["Species"], "Homo sapiens")

        legacy = "Bacteria (superkingdom), Bacillota (phylum), Bacilli (class)"
        parsed_legacy = parse_uniprot_lineage(legacy, "Bacillus subtilis")
        self.assertEqual(parsed_legacy["Superkingdom"], "Bacteria")
        self.assertEqual(parsed_legacy["Phylum"], "Bacillota")
        self.assertEqual(parsed_legacy["Species"], "Bacillus subtilis")

        ncbi_ranks = parse_ncbi_lineage_pairs(
            [("domain", "Bacteria"), ("phylum", "Pseudomonadota"), ("genus", "Escherichia")],
            "Escherichia coli",
        )
        self.assertEqual(ncbi_ranks["Superkingdom"], "Bacteria")
        self.assertEqual(ncbi_ranks["Phylum"], "Pseudomonadota")
        self.assertEqual(ncbi_ranks["Species"], "Escherichia coli")

    def test_deterministic_one_to_many_tie_breaking(self):
        cands = [
            {"Entry": "A0A999", "Reviewed": "unreviewed", "Proteomes": "", "Fragment": "fragment", "Annotation": "2.0"},
            {"Entry": "Q99999", "Reviewed": "reviewed", "Proteomes": "", "Fragment": "", "Annotation": "4.0"},
            {"Entry": "P00918", "Reviewed": "reviewed", "Proteomes": "UP000005640", "Fragment": "", "Annotation": "5.0"},
            {"Entry": "P00919", "Reviewed": "reviewed", "Proteomes": "UP000005640", "Fragment": "", "Annotation": "5.0"},
        ]
        best = select_best_uniprot_record(cands)
        self.assertEqual(best["Entry"], "P00918")

    def test_evaluate_match_status_covers_all_cases(self):
        self.assertEqual(evaluate_match_status("MKT", 3, matched_via_md5=True), "exact_seq")
        self.assertEqual(evaluate_match_status("MKT", 3), "id_match_same_len")
        self.assertEqual(evaluate_match_status("MKT", 10, crop_range="1-3"), "cropped_domain")
        self.assertEqual(evaluate_match_status("MKT", 10), "id_match_shorter")
        self.assertEqual(evaluate_match_status("MKTLL", 3), "id_match_len_differs")
        self.assertEqual(evaluate_match_status("", 3), "id_only")
        # Opt-in residue-level verification when db_sequence is supplied
        self.assertEqual(evaluate_match_status("m-kt*", 3, db_sequence="MKT"), "exact_seq")
        self.assertEqual(evaluate_match_status("KTL", 10, db_sequence="AMKTLLVVVV"), "subsequence_match")
        self.assertEqual(evaluate_match_status("KTL", 10, db_sequence="AMKTLLVVVV", crop_range="2-4"), "subsequence_match")
        self.assertEqual(evaluate_match_status("MKX", 3, db_sequence="MKT"), "id_match_seq_differs")
        self.assertEqual(evaluate_match_status("", 3, db_sequence="MKT"), "id_only")

    def test_domain_architecture_and_count_from_ft_domain_and_pfam_fallback(self):
        self.assertIn("ft_domain", UNIPROT_ALL_FIELDS)

        # Single domain
        single = 'DOMAIN 25..248; /note="Carbonic anhydrase"; /evidence="ECO:0000255"'
        self.assertEqual(parse_uniprot_domain_ft(single), ["Carbonic anhydrase"])

        # Multiple domains out of coordinate order are sorted N->C
        multi = (
            'DOMAIN 260..515; /note="Protein kinase"; /evidence="ECO:0000255"; '
            'DOMAIN 140..235; /note="SH2"; DOMAIN <12..105; /note="SH3"'
        )
        self.assertEqual(parse_uniprot_domain_ft(multi), ["SH3", "SH2", "Protein kinase"])

        norm_multi = normalize_uniprot_record({
            "Entry": "P12931",
            "Reviewed": "reviewed",
            "Domain [FT]": multi,
            "Pfam": "PF00018; PF00017; PF07714;",
        })
        self.assertEqual(norm_multi["Domain_Architecture"], "SH3 -> SH2 -> Protein kinase")
        self.assertEqual(norm_multi["Domain_Count"], 3.0)

        # Pfam fallback when Domain [FT] is empty
        norm_pfam = normalize_uniprot_record({
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Domain [FT]": "",
            "Pfam": "PF00194; PF00484;",
        })
        self.assertEqual(norm_pfam["Domain_Architecture"], "PF00194 -> PF00484")
        self.assertEqual(norm_pfam["Domain_Count"], 2.0)

        # Empty when neither Domain [FT] nor Pfam exists
        norm_empty = normalize_uniprot_record({"Entry": "Q00001", "Reviewed": "unreviewed"})
        self.assertEqual(norm_empty["Domain_Architecture"], "")
        self.assertTrue(np.isnan(norm_empty["Domain_Count"]))

    def test_compute_lca_taxonomy_preserves_shared_ranks_and_blanks_divergent(self):
        cands = [
            {
                "Entry": "P00001",
                "Reviewed": "reviewed",
                "Proteomes": "UP000000625",
                "Annotation": "5.0",
                "Organism": "Escherichia coli (strain K12)",
                "Organism (ID)": "83333",
                "Taxonomic lineage": (
                    "Bacteria (domain), Pseudomonadota (phylum), Gammaproteobacteria (class), "
                    "Enterobacterales (order), Enterobacteriaceae (family), Escherichia (genus)"
                ),
            },
            {
                "Entry": "Q00002",
                "Reviewed": "unreviewed",
                "Proteomes": "",
                "Annotation": "3.0",
                "Organism": "Salmonella enterica",
                "Organism (ID)": "28901",
                "Taxonomic lineage": (
                    "Bacteria (domain), Pseudomonadota (phylum), Gammaproteobacteria (class), "
                    "Enterobacterales (order), Enterobacteriaceae (family), Salmonella (genus)"
                ),
            },
        ]
        lca = compute_lca_taxonomy(cands)
        self.assertEqual(lca["Superkingdom"], "Bacteria")
        self.assertEqual(lca["Kingdom"], "")
        self.assertEqual(lca["Phylum"], "Pseudomonadota")
        self.assertEqual(lca["Class"], "Gammaproteobacteria")
        self.assertEqual(lca["Order"], "Enterobacterales")
        self.assertEqual(lca["Family"], "Enterobacteriaceae")
        self.assertEqual(lca["Genus"], "")
        self.assertEqual(lca["Species"], "")
        self.assertEqual(lca["Taxon_ID"], "")
        self.assertEqual(lca["Organism"], "Enterobacteriaceae (LCA)")

        # Same species/taxon across two records preserves full taxonomy and Taxon_ID
        same_org = [cands[0], {**cands[0], "Entry": "P00002", "Organism": "Escherichia coli"}]
        lca_same = compute_lca_taxonomy(same_org)
        self.assertEqual(lca_same["Taxon_ID"], "83333")
        self.assertEqual(lca_same["Genus"], "Escherichia")
        self.assertEqual(lca_same["Organism"], "Escherichia coli (strain K12)")

        # Divergence at Superkingdom blanks all ranks and labels Root (LCA)
        root_div = compute_lca_taxonomy([
            cands[0],
            {
                "Entry": "P00918",
                "Organism": "Homo sapiens (Human)",
                "Organism (ID)": "9606",
                "Taxonomic lineage": "Eukaryota (domain), Metazoa (kingdom), Chordata (phylum)",
            },
        ])
        self.assertEqual(root_div["Superkingdom"], "")
        self.assertEqual(root_div["Phylum"], "")
        self.assertEqual(root_div["Taxon_ID"], "")
        self.assertEqual(root_div["Organism"], "Root (LCA)")


class DatabaseClientAndCacheTests(unittest.TestCase):
    def test_sqlite_cache_ttl_lru_and_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "cache.sqlite3")
            cache = MetadataCache(db, ttl_seconds=100.0, max_bytes=500)
            cache.put_many("uniprotkb", NS_UNIPROT, {"P00918": [{"Entry": "P00918"}]}, now=1000.0)
            self.assertEqual(cache.count_cached([("uniprotkb", NS_UNIPROT, "P00918")], now=1050.0), 1)
            hit = cache.get_many("uniprotkb", NS_UNIPROT, ["P00918"], now=1050.0)
            self.assertIn("P00918", hit)
            # Expired beyond TTL
            expired = cache.get_many("uniprotkb", NS_UNIPROT, ["P00918"], now=1200.0)
            self.assertEqual(expired, {})

            # LRU pruning when exceeding max_bytes
            big = "X" * 240
            cache.put_many("uniprotkb", NS_UNIPROT, {"A1": [{"v": big}]}, now=2000.0)
            cache.put_many("uniprotkb", NS_UNIPROT, {"A2": [{"v": big}]}, now=2001.0)
            cache.put_many("uniprotkb", NS_UNIPROT, {"A3": [{"v": big}]}, now=2002.0)
            remaining = cache.get_many("uniprotkb", NS_UNIPROT, ["A1", "A2", "A3"], now=2003.0)
            self.assertNotIn("A1", remaining)
            self.assertIn("A3", remaining)

    def test_sqlite_cache_stats_and_clear_handle_missing_and_populated_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_db = os.path.join(tmp, "subdir", "cache.sqlite3")
            cache = MetadataCache(missing_db)
            empty_stats = cache.stats()
            self.assertEqual(empty_stats["entry_count"], 0)
            self.assertEqual(empty_stats["size_bytes"], 0)
            self.assertEqual(empty_stats["path"], os.path.abspath(missing_db))
            self.assertEqual(empty_stats["ttl_days"], 30)
            self.assertGreater(empty_stats["max_bytes"], 0)
            # Reading stats or clearing a missing DB must NOT create an empty file.
            self.assertFalse(os.path.exists(missing_db))
            self.assertEqual(cache.clear(), 0)
            self.assertFalse(os.path.exists(missing_db))

            cache.put_many("uniprotkb", NS_UNIPROT, {
                "P00918": [{"Entry": "P00918", "Protein names": "CA2"}],
                "Q9Y261": [{"Entry": "Q9Y261", "Protein names": "FOXA2"}],
            })
            populated = cache.stats()
            self.assertEqual(populated["entry_count"], 2)
            self.assertGreater(populated["size_bytes"], 0)

            deleted = cache.clear()
            self.assertEqual(deleted, 2)
            after_clear = cache.stats()
            self.assertEqual(after_clear["entry_count"], 0)
            self.assertEqual(after_clear["size_bytes"], 0)
            self.assertEqual(cache.get_many("uniprotkb", NS_UNIPROT, ["P00918", "Q9Y261"]), {})

    def test_verify_sequences_classifies_residues_and_isolates_unverified_cache(self):
        api = _FakeDatabaseApi()
        full_seq = "MSHHWGYGKHNGPEHWHKDF"
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Organism": "Homo sapiens (Human)",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": str(len(full_seq)),
            "Annotation": "5.0",
            "Sequence": full_seq,
        }]
        headers = [
            "sp|P00918|CAH2_EXACT",
            "sp|P00918|CAH2_SUB/4-13",
            "sp|P00918|CAH2_DIFF",
        ]
        seqs = {
            "sp|P00918|CAH2_EXACT": full_seq,
            "sp|P00918|CAH2_SUB/4-13": full_seq[3:13],
            "sp|P00918|CAH2_DIFF": "A" + full_seq[1:],  # same length, mutated N-terminus!
        }
        identities = resolve_node_identities(headers, sequences_map=seqs, mode="header_only")
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            # 1. Fast non-verified fetch caches under "uniprotkb" without requesting "sequence"
            res_fast = fetch_database_metadata(
                identities,
                ["core", "provenance"],
                full_headers=headers,
                sequences_map=seqs,
                use_ncbi_fallback=False,
                verify_sequences=False,
                cache_path=cache_path,
                http_client=http,
            )
            stream_urls_fast = [u for _m, u in api.calls if "/results/stream/" in u]
            self.assertEqual(len(stream_urls_fast), 1)
            self.assertNotIn("sequence", urllib.parse.parse_qs(urllib.parse.urlsplit(stream_urls_fast[0]).query)["fields"][0].split(","))
            self.assertEqual(res_fast.columns["DB_Match_Status"]["values"][0], "id_match_same_len")
            self.assertEqual(res_fast.columns["DB_Match_Status"]["values"][1], "cropped_domain")
            self.assertEqual(res_fast.columns["DB_Match_Status"]["values"][2], "id_match_same_len")
            self.assertNotIn("Sequence", res_fast.columns)

            # 2. Opt-in verify_sequences=True MUST NOT be bypassed by the unverified cache!
            calls_before_verify = len(api.calls)
            res_verified = fetch_database_metadata(
                identities,
                ["core", "provenance"],
                full_headers=headers,
                sequences_map=seqs,
                use_ncbi_fallback=False,
                verify_sequences=True,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertGreater(len(api.calls), calls_before_verify)
            self.assertEqual(res_verified.cache_hits, 0)
            self.assertEqual(res_verified.network_queries, 1)
            stream_urls_verified = [u for _m, u in api.calls[calls_before_verify:] if "/results/stream/" in u]
            self.assertEqual(len(stream_urls_verified), 1)
            self.assertIn("sequence", urllib.parse.parse_qs(urllib.parse.urlsplit(stream_urls_verified[0]).query)["fields"][0].split(","))
            self.assertEqual(res_verified.columns["DB_Match_Status"]["values"][0], "exact_seq")
            self.assertEqual(res_verified.columns["DB_Match_Status"]["values"][1], "subsequence_match")
            self.assertEqual(res_verified.columns["DB_Match_Status"]["values"][2], "id_match_seq_differs")
            # Raw Sequence must NEVER be exposed as a metadata column!
            self.assertNotIn("Sequence", res_verified.columns)
            self.assertNotIn("_db_sequence", res_verified.columns)

            # 3. Subsequent verify_sequences=True run hits the "uniprotkb_seq" cache with zero HTTP calls!
            calls_after_verify = len(api.calls)
            res_verified_cached = fetch_database_metadata(
                identities,
                ["core", "provenance"],
                full_headers=headers,
                sequences_map=seqs,
                use_ncbi_fallback=False,
                verify_sequences=True,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(len(api.calls), calls_after_verify)
            self.assertEqual(res_verified_cached.cache_hits, 1)
            self.assertEqual(res_verified_cached.network_queries, 0)
            self.assertEqual(res_verified_cached.columns["DB_Match_Status"]["values"][0], "exact_seq")
            self.assertEqual(res_verified_cached.columns["DB_Match_Status"]["values"][1], "subsequence_match")
            self.assertEqual(res_verified_cached.columns["DB_Match_Status"]["values"][2], "id_match_seq_differs")

    def test_end_to_end_orchestration_retries_uniparc_ncbi_uniref_and_caching(self):
        api = _FakeDatabaseApi()
        api.transient_429_remaining = 1  # exercise 429 retry-after handling

        seq_custom = "MKTLLLTLVVVTIVCLDLGYT"
        md5_custom = sequence_md5(seq_custom)

        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": 'Carbonic anhydrase 2 ("CA-II" 5\'-test)',
            "Gene Names (primary)": "CA2",
            "Organism": "Homo sapiens (Human)",
            "Organism (ID)": "9606",
            "Taxonomic lineage": "Eukaryota (domain), Metazoa (kingdom), Chordata (phylum), Homo (genus)",
            "Length": "10",
            "Fragment": "",
            "Annotation": "5.0",
            "Proteomes": "UP000005640",
            "EC number": "4.2.1.1;",
            "Pfam": "PF00194;",
            "InterPro": "IPR001148;",
            "PDB": "1CA2;",
            "AlphaFoldDB": "P00918;",
            "Rhea ID": "RHEA:10748 RHEA:23056",
            "KEGG": "hsa:760;",
            "UniParc": "UPI0000110BA2",
        }]
        api.uniparc_entries[md5_custom] = {
            "uniParcId": "UPI0000999999",
            "uniProtKBAccessions": ["Q9Y261"],
            "commonTaxons": [],
            "sequence": {"length": len(seq_custom), "md5": md5_custom},
        }
        api.uniprot_rows[(NS_UNIPROT, "Q9Y261")] = [{
            "Entry": "Q9Y261",
            "Reviewed": "reviewed",
            "Protein names": "Hepatocyte nuclear factor 3-beta",
            "Gene Names (primary)": "FOXA2",
            "Organism": "Homo sapiens (Human)",
            "Organism (ID)": "9606",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": str(len(seq_custom)),
            "Fragment": "",
            "Annotation": "5.0",
            "Proteomes": "UP000005640",
            "Pfam": "PF00250;",
        }]
        api.ncbi_proteins["WP_012345678.1"] = {
            "caption": "WP_012345678",
            "accessionversion": "WP_012345678.1",
            "title": "zinc-dependent hydrolase [Escherichia coli]",
            "organism": "Escherichia coli",
            "taxid": 562,
            "slen": 15,
        }
        api.ncbi_taxonomy["562"] = (
            "Escherichia coli",
            "species",
            [("domain", "Bacteria"), ("phylum", "Pseudomonadota"), ("genus", "Escherichia")],
        )
        api.uniref_map[("UniRef90", "P00918")] = "UniRef90_P00918"
        api.uniref_map[("UniRef50", "P00918")] = "UniRef50_P00918"

        headers = [
            "sp|P00918|CAH2_HUMAN",
            "MyCustomUnlabeledSeq",
            "WP_012345678.1",
            "TotallyUnknownNoSeq",
        ]
        seqs = {
            "sp|P00918|CAH2_HUMAN": "MSHHWGYGKH",
            "MyCustomUnlabeledSeq": seq_custom,
            "WP_012345678.1": "A" * 15,
        }
        identities = resolve_node_identities(headers, sequences_map=seqs, mode="auto")
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            stages = []
            res = fetch_database_metadata(
                identities,
                ["core", "taxonomy", "function", "domains", "structure", "uniref", "provenance"],
                full_headers=headers,
                sequences_map=seqs,
                use_ncbi_fallback=True,
                cache_path=cache_path,
                http_client=http,
                progress_callback=lambda st, c, t, m: stages.append(st),
            )
            self.assertEqual(res.total_target_nodes, 4)
            self.assertEqual(res.matched_nodes, 3)
            self.assertEqual(res.unmatched_nodes, 1)
            self.assertEqual(res.columns["DB_Accession"]["values"][0], "P00918")
            self.assertEqual(res.columns["Reviewed"]["values"][0], "Swiss-Prot")
            self.assertEqual(res.columns["Pfam"]["values"][0], "PF00194")
            self.assertEqual(res.columns["Rhea_ID"]["values"][0], "RHEA:10748; RHEA:23056")
            self.assertEqual(res.columns["UniRef90"]["values"][0], "UniRef90_P00918")
            self.assertEqual(res.columns["DB_Match_Status"]["values"][0], "id_match_same_len")
            # Node 1 rescued purely via MD5 checksum!
            self.assertEqual(res.columns["DB_Accession"]["values"][1], "Q9Y261")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][1], "uniparc_md5")
            self.assertEqual(res.columns["DB_Match_Status"]["values"][1], "exact_seq")
            # Node 2 rescued via NCBI esummary + taxonomy XML!
            self.assertEqual(res.columns["DB_Accession"]["values"][2], "WP_012345678.1")
            self.assertEqual(res.columns["Protein_Name"]["values"][2], "zinc-dependent hydrolase")
            self.assertEqual(res.columns["Superkingdom"]["values"][2], "Bacteria")
            self.assertEqual(res.columns["Phylum"]["values"][2], "Pseudomonadota")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][2], "ncbi_esummary")
            # Node 3 unmatched cleanly
            self.assertEqual(res.columns["DB_Match_Method"]["values"][3], "unmatched")
            self.assertEqual(res.columns["DB_Match_Status"]["values"][3], "unmatched")
            self.assertEqual(res.columns["DB_Hit_Count"]["values"][3], 0.0)
            self.assertTrue(len(stages) >= 3)

            # Second run should be 100% served from local SQLite cache (ZERO HTTP calls!)
            calls_before = len(api.calls)
            res2 = fetch_database_metadata(
                identities,
                ["core", "taxonomy", "uniref", "provenance"],
                full_headers=headers,
                sequences_map=seqs,
                use_ncbi_fallback=True,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(len(api.calls), calls_before)
            self.assertEqual(res2.network_queries, 0)
            self.assertGreater(res2.cache_hits, 0)
            self.assertEqual(res2.matched_nodes, 3)

    def test_uniprot_chunk_size_scales_down_for_external_namespaces(self):
        self.assertEqual(uniprot_chunk_size(NS_UNIPROT), UNIPROT_IDMAP_CHUNK_SIZE)
        self.assertEqual(UNIPROT_IDMAP_CHUNK_SIZE, 2_000)
        self.assertEqual(UNIPROT_EXTERNAL_CHUNK_SIZE, 500)
        self.assertEqual(UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE, 100)
        for ns in (NS_GENBANK, NS_REFSEQ, NS_PDB, NS_UNIPARC):
            self.assertEqual(uniprot_chunk_size(ns), UNIPROT_EXTERNAL_CHUNK_SIZE)

    def test_incremental_per_chunk_cache_survives_mid_fetch_cancellation(self):
        import utilities.Database_Metadata_Client as db_client

        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_GENBANK, "KAI9460880.1")] = [{
            "Entry": "A0A1111111",
            "Reviewed": "unreviewed",
            "Protein names": "Barwin-like endoglucanase",
            "Organism": "Lactarius psammicola",
            "Taxonomic lineage": "Eukaryota (domain), Fungi (kingdom), Basidiomycota (phylum)",
            "Length": "101",
            "Annotation": "2.0",
        }]
        api.uniprot_rows[(NS_GENBANK, "KAK7613448.1")] = [{
            "Entry": "A0A2222222",
            "Reviewed": "unreviewed",
            "Protein names": "Rare lipoprotein A",
            "Organism": "Phyllosticta paracitricarpa",
            "Taxonomic lineage": "Eukaryota (domain), Fungi (kingdom), Ascomycota (phylum)",
            "Length": "82",
            "Annotation": "2.0",
        }]
        handle = JobHandle()
        submitted_chunks: list[list[str]] = []

        def interrupting_opener(request, timeout=15.0):
            if urllib.parse.urlsplit(request.full_url).path == "/idmapping/run":
                form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                chunk_ids = [x.strip() for x in form["ids"][0].split(",") if x.strip()]
                submitted_chunks.append(chunk_ids)
                if len(submitted_chunks) == 2:
                    handle.request()
                    raise JobCancelled("Cancelled on second chunk")
            return api.opener(request, timeout=timeout)

        headers = ["KAI9460880.1|barwin", "KAK7613448.1|rlpA"]
        identities = resolve_node_identities(headers, mode="header_only")
        http_first = PoliteHttpClient(opener=interrupting_opener, no_redirect_opener=interrupting_opener)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            with mock.patch.object(db_client, "UNIPROT_EXTERNAL_CHUNK_SIZE", 1):
                with self.assertRaises(JobCancelled):
                    fetch_database_metadata(
                        identities,
                        ["core"],
                        full_headers=headers,
                        use_ncbi_fallback=False,
                        max_workers=1,
                        cache_path=cache_path,
                        http_client=http_first,
                        job=handle,
                    )
                # Chunk 1 MUST already be saved in SQLite even though chunk 2 was cancelled!
                cached_chunk1 = MetadataCache(cache_path).get_many(
                    "uniprotkb", NS_GENBANK, ["KAI9460880.1", "KAK7613448.1"]
                )
                self.assertIn("KAI9460880.1", cached_chunk1)
                self.assertNotIn("KAK7613448.1", cached_chunk1)

                # Retry queries ONLY the second ID over the network; first comes from cache.
                retry_submitted: list[list[str]] = []

                def retry_opener(request, timeout=15.0):
                    if urllib.parse.urlsplit(request.full_url).path == "/idmapping/run":
                        form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                        retry_submitted.append([x.strip() for x in form["ids"][0].split(",") if x.strip()])
                    return api.opener(request, timeout=timeout)

                http_retry = PoliteHttpClient(opener=retry_opener, no_redirect_opener=retry_opener)
                res = fetch_database_metadata(
                    identities,
                    ["core"],
                    full_headers=headers,
                    use_ncbi_fallback=False,
                    cache_path=cache_path,
                    http_client=http_retry,
                )
                self.assertEqual(retry_submitted, [["KAK7613448.1"]])
                self.assertEqual(res.cache_hits, 1)
                self.assertEqual(res.network_queries, 1)
                self.assertEqual(res.matched_nodes, 2)
                self.assertEqual(res.columns["DB_Accession"]["values"][0], "A0A1111111")
                self.assertEqual(res.columns["DB_Accession"]["values"][1], "A0A2222222")

    def test_progress_is_monotonic_and_reports_live_uniprot_polling(self):
        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Organism": "Homo sapiens (Human)",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "10",
            "Annotation": "5.0",
        }]
        seq = "MSHHWGYGKH"
        md5 = sequence_md5(seq)
        api.uniparc_entries[md5] = {
            "uniParcId": "UPI0000110BA2",
            "uniProtKBAccessions": ["P00918"],
            "commonTaxons": [],
            "sequence": {"length": len(seq), "md5": md5},
        }
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)

        # 1. Pure UniProtKB fetch emits live poll elapsed text and fills 2..99% monotonically
        events: list[tuple[str, int, int, str]] = []
        identities = resolve_node_identities(["sp|P00918|CAH2_HUMAN"], mode="header_only")
        with tempfile.TemporaryDirectory() as tmp:
            fetch_database_metadata(
                identities,
                ["core"],
                use_ncbi_fallback=False,
                cache_path=os.path.join(tmp, "cache1.sqlite3"),
                http_client=http,
                progress_callback=lambda st, c, t, m: events.append((st, c, t, m)),
            )
        self.assertTrue(len(events) >= 4, events)
        pcts = [c for _st, c, _t, _m in events]
        self.assertTrue(all(t == 100 for _st, _c, t, _m in events))
        self.assertEqual(pcts, sorted(pcts), f"Progress jumped backwards: {events}")
        self.assertGreaterEqual(pcts[0], 2)
        self.assertEqual(pcts[-1], 99)
        self.assertTrue(
            any("Waiting on UniProtKB" in m and "s elapsed" in m for _st, _c, _t, m in events),
            f"Expected live UniProt polling update in {events}",
        )

        # 2. sequence_first mode starts near 2% (not jumped to >50%) and advances monotonically
        seq_events: list[tuple[str, int, int, str]] = []
        seq_idents = resolve_node_identities(
            ["CustomSeq"], sequences_map={"CustomSeq": seq}, mode="sequence_first"
        )
        with tempfile.TemporaryDirectory() as tmp:
            fetch_database_metadata(
                seq_idents,
                ["core"],
                sequences_map={"CustomSeq": seq},
                use_ncbi_fallback=False,
                cache_path=os.path.join(tmp, "cache2.sqlite3"),
                http_client=http,
                progress_callback=lambda st, c, t, m: seq_events.append((st, c, t, m)),
            )
        seq_pcts = [c for _st, c, _t, _m in seq_events]
        self.assertEqual(seq_pcts, sorted(seq_pcts), f"Sequence-first progress jumped backwards: {seq_events}")
        self.assertLessEqual(seq_pcts[0], 10, f"Sequence-first started too high: {seq_events}")
        self.assertEqual(seq_pcts[-1], 99)

    def test_ncbi_efetch_gbseq_xml_parsing_caching_and_nonfatal_failure(self):
        xml_doc = """<?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE GBSet PUBLIC "-//NCBI//NCBI GBSeq/EN" "https://www.ncbi.nlm.nih.gov/dtd/NCBI_GBSeq.dtd">
        <GBSet>
          <GBSeq>
            <GBSeq_accession-version>KAI9460880.1</GBSeq_accession-version>
            <GBSeq_primary-accession>KAI9460880</GBSeq_primary-accession>
            <GBSeq_feature-table>
              <GBFeature>
                <GBFeature_key>Protein</GBFeature_key>
                <GBFeature_quals>
                  <GBQualifier><GBQualifier_name>product</GBQualifier_name><GBQualifier_value>bifunctional hydrolase</GBQualifier_value></GBQualifier>
                  <GBQualifier><GBQualifier_name>EC_number</GBQualifier_name><GBQualifier_value>3.2.1.4</GBQualifier_value></GBQualifier>
                </GBFeature_quals>
              </GBFeature>
              <GBFeature>
                <GBFeature_key>Region</GBFeature_key>
                <GBFeature_intervals><GBInterval><GBInterval_from>180</GBInterval_from><GBInterval_to>310</GBInterval_to></GBInterval></GBFeature_intervals>
                <GBFeature_quals>
                  <GBQualifier><GBQualifier_name>region_name</GBQualifier_name><GBQualifier_value>CBM1</GBQualifier_value></GBQualifier>
                  <GBQualifier><GBQualifier_name>db_xref</GBQualifier_name><GBQualifier_value>CDD:279001</GBQualifier_value></GBQualifier>
                </GBFeature_quals>
              </GBFeature>
              <GBFeature>
                <GBFeature_key>Region</GBFeature_key>
                <GBFeature_intervals><GBInterval><GBInterval_from>15</GBInterval_from><GBInterval_to>165</GBInterval_to></GBInterval></GBFeature_intervals>
                <GBFeature_quals>
                  <GBQualifier><GBQualifier_name>region_name</GBQualifier_name><GBQualifier_value>Barwin</GBQualifier_value></GBQualifier>
                  <GBQualifier><GBQualifier_name>note</GBQualifier_name><GBQualifier_value>Barwin-like endoglucanase; pfam00967</GBQualifier_value></GBQualifier>
                  <GBQualifier><GBQualifier_name>db_xref</GBQualifier_name><GBQualifier_value>CDD:278900</GBQualifier_value></GBQualifier>
                </GBFeature_quals>
              </GBFeature>
              <GBFeature>
                <GBFeature_key>CDS</GBFeature_key>
                <GBFeature_quals>
                  <GBQualifier><GBQualifier_name>gene</GBQualifier_name><GBQualifier_value>cel45A</GBQualifier_value></GBQualifier>
                  <GBQualifier><GBQualifier_name>locus_tag</GBQualifier_name><GBQualifier_value>LAC_0042</GBQualifier_value></GBQualifier>
                  <GBQualifier><GBQualifier_name>EC_number</GBQualifier_name><GBQualifier_value>3.2.1.4</GBQualifier_value></GBQualifier>
                  <GBQualifier><GBQualifier_name>EC_number</GBQualifier_name><GBQualifier_value>3.2.1.91</GBQualifier_value></GBQualifier>
                </GBFeature_quals>
              </GBFeature>
            </GBSeq_feature-table>
          </GBSeq>
        </GBSet>"""

        parsed = parse_gbseq_xml(xml_doc)
        rec = parsed["KAI9460880.1"]
        self.assertEqual(rec["gene"], "cel45A")
        self.assertEqual(rec["ec_numbers"], ["3.2.1.4", "3.2.1.91"])
        self.assertEqual([r["name"] for r in rec["regions"]], ["Barwin", "CBM1"])
        self.assertEqual(rec["regions"][0]["cdd_ids"], ["CDD:278900"])

        # End-to-end NCBI fallback + GenPept efetch + SQLite cache
        api = _FakeDatabaseApi()
        api.ncbi_proteins["KAI9460880.1"] = {
            "caption": "KAI9460880",
            "accessionversion": "KAI9460880.1",
            "title": "bifunctional hydrolase [Lactarius psammicola]",
            "organism": "Lactarius psammicola",
            "taxid": 99001,
            "slen": 320,
        }
        api.ncbi_genpept_xml["KAI9460880.1"] = xml_doc[xml_doc.index("<GBSeq>"):xml_doc.rindex("</GBSeq>") + len("</GBSeq>")]
        api.ncbi_taxonomy["99001"] = (
            "Lactarius psammicola",
            "species",
            [("domain", "Eukaryota"), ("kingdom", "Fungi"), ("phylum", "Basidiomycota")],
        )
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)
        identities = resolve_node_identities(["KAI9460880.1"], mode="header_only")

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            res = fetch_database_metadata(
                identities,
                ["core", "domains", "provenance"],
                use_ncbi_fallback=True,
                use_ncbi_efetch=True,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(res.matched_nodes, 1)
            self.assertEqual(res.warnings, [])
            self.assertEqual(res.columns["Gene_Name"]["values"][0], "cel45A")
            self.assertEqual(res.columns["EC_Number"]["values"][0], "3.2.1.4; 3.2.1.91")
            self.assertEqual(res.columns["Domain_Architecture"]["values"][0], "Barwin -> CBM1")
            self.assertEqual(res.columns["Domain_Count"]["values"][0], 2.0)
            self.assertEqual(res.columns["Phylum"]["values"][0], "Basidiomycota")

            # Verify cached under provider "ncbi_genpept" and zero HTTP calls on second run
            cached_gp = MetadataCache(cache_path).get_many("ncbi_genpept", "protein", ["KAI9460880.1"])
            self.assertIn("KAI9460880.1", cached_gp)
            calls_before = len(api.calls)
            res2 = fetch_database_metadata(
                identities,
                ["core", "domains"],
                use_ncbi_fallback=True,
                use_ncbi_efetch=True,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(len(api.calls), calls_before)
            self.assertEqual(res2.columns["Domain_Architecture"]["values"][0], "Barwin -> CBM1")

        # Non-fatal efetch failure keeps esummary + taxonomy data intact and logs warning
        api_err = _FakeDatabaseApi()
        api_err.ncbi_proteins["KAI9460880.1"] = api.ncbi_proteins["KAI9460880.1"]
        api_err.ncbi_taxonomy["99001"] = api.ncbi_taxonomy["99001"]
        api_err.fail_ncbi_efetch_protein = True
        http_err = PoliteHttpClient(opener=api_err.opener, no_redirect_opener=api_err.opener, max_retries=0)
        with tempfile.TemporaryDirectory() as tmp:
            res_err = fetch_database_metadata(
                identities,
                ["core", "domains"],
                use_ncbi_fallback=True,
                use_ncbi_efetch=True,
                cache_path=os.path.join(tmp, "cache.sqlite3"),
                http_client=http_err,
            )
            self.assertEqual(res_err.matched_nodes, 1)
            self.assertEqual(res_err.columns["Protein_Name"]["values"][0], "bifunctional hydrolase")
            self.assertEqual(res_err.columns["Phylum"]["values"][0], "Basidiomycota")
            self.assertTrue(any("efetch" in w.lower() for w in res_err.warnings), res_err.warnings)

    def test_concurrent_uniprot_chunks_parallel_execution_cache_progress_and_cancel(self):
        import utilities.Database_Metadata_Client as db_client

        api = _FakeDatabaseApi()
        ids = ["CAA10001.1", "CAA10002.1", "CAA10003.1", "CAA10004.1"]
        for i, gb_id in enumerate(ids, 1):
            api.uniprot_rows[(NS_GENBANK, gb_id)] = [{
                "Entry": f"P0000{i}",
                "Reviewed": "reviewed",
                "Protein names": f"Enzyme {i}",
                "Organism": "Escherichia coli",
                "Taxonomic lineage": "Bacteria (domain), Pseudomonadota (phylum)",
                "Length": "100",
                "Annotation": "5.0",
            }]
            api.uniref_map[("UniRef90", f"P0000{i}")] = f"UniRef90_P0000{i}"

        # Barrier proves two UniProtKB jobs truly execute in parallel under max_workers=2!
        barrier = threading.Barrier(2, timeout=5.0)
        barrier_tripped = threading.Event()
        poll_lock = threading.Lock()
        first_two_seen = 0

        def parallel_opener(request, timeout=15.0):
            nonlocal first_two_seen
            path = urllib.parse.urlsplit(request.full_url).path
            if path.startswith("/idmapping/status/"):
                should_wait = False
                with poll_lock:
                    if first_two_seen < 2:
                        first_two_seen += 1
                        should_wait = True
                if should_wait:
                    barrier.wait()
                    barrier_tripped.set()
            return api.opener(request, timeout=timeout)

        identities = resolve_node_identities(ids, mode="header_only")
        http = PoliteHttpClient(opener=parallel_opener, no_redirect_opener=parallel_opener)
        events: list[tuple[str, int, int, str]] = []

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            with mock.patch.object(db_client, "UNIPROT_EXTERNAL_CHUNK_SIZE", 1), \
                    mock.patch.object(db_client, "UNIPROT_IDMAP_CHUNK_SIZE", 2):
                res = fetch_database_metadata(
                    identities,
                    ["core", "uniref"],
                    use_ncbi_fallback=False,
                    max_workers=2,
                    cache_path=cache_path,
                    http_client=http,
                    progress_callback=lambda st, c, t, m: events.append((st, c, t, m)),
                )
            self.assertTrue(barrier_tripped.is_set(), "Expected 2 concurrent UniProt chunks to overlap")
            self.assertEqual(res.matched_nodes, 4)
            self.assertEqual([res.columns["DB_Accession"]["values"][i] for i in range(4)], ["P00001", "P00002", "P00003", "P00004"])
            self.assertEqual(res.columns["UniRef90"]["values"][3], "UniRef90_P00004")
            pcts = [c for _st, c, _t, _m in events]
            self.assertEqual(pcts, sorted(pcts), f"Concurrent progress went backwards: {events}")
            self.assertEqual(pcts[-1], 99)

            # All 4 chunks persisted cleanly to SQLite -> 0 HTTP calls on retry
            calls_before = len(api.calls)
            res_cached = fetch_database_metadata(
                identities,
                ["core", "uniref"],
                use_ncbi_fallback=False,
                max_workers=2,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(len(api.calls), calls_before)
            self.assertEqual(res_cached.matched_nodes, 4)

        # Prompt cancellation with 2 concurrent workers does not hang worker threads
        cancel_handle = JobHandle()
        cancel_api = _FakeDatabaseApi()
        cancel_api.delay_s = 0.02
        entered_count = 0
        entered_lock = threading.Lock()

        def cancelling_opener(request, timeout=15.0):
            nonlocal entered_count
            if urllib.parse.urlsplit(request.full_url).path.startswith("/idmapping/status/"):
                with entered_lock:
                    entered_count += 1
                    if entered_count >= 2:
                        cancel_handle.request()
            return cancel_api.opener(request, timeout=timeout)

        http_cancel = PoliteHttpClient(opener=cancelling_opener, no_redirect_opener=cancelling_opener)
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.monotonic()
            with mock.patch.object(db_client, "UNIPROT_EXTERNAL_CHUNK_SIZE", 1):
                with self.assertRaises(JobCancelled):
                    fetch_database_metadata(
                        identities,
                        ["core"],
                        use_ncbi_fallback=False,
                        max_workers=2,
                        cache_path=os.path.join(tmp, "cancel.sqlite3"),
                        http_client=http_cancel,
                        job=cancel_handle,
                    )
            self.assertLess(time.monotonic() - t0, 3.0, "Concurrent cancellation hung")

    def test_lca_taxonomy_flag_in_fetch_database_metadata(self):
        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_REFSEQ, "WP_099999999.1")] = [
            {
                "Entry": "P11111",
                "Reviewed": "reviewed",
                "Protein names": "Conserved hydrolase",
                "Gene Names (primary)": "hydA",
                "Organism": "Escherichia coli (strain K12)",
                "Organism (ID)": "83333",
                "Taxonomic lineage": (
                    "Bacteria (domain), Pseudomonadota (phylum), Gammaproteobacteria (class), "
                    "Enterobacterales (order), Enterobacteriaceae (family), Escherichia (genus)"
                ),
                "Length": "120",
                "Annotation": "5.0",
                "Proteomes": "UP000000625",
                "Pfam": "PF00194;",
            },
            {
                "Entry": "Q22222",
                "Reviewed": "unreviewed",
                "Protein names": "Conserved hydrolase",
                "Organism": "Salmonella enterica",
                "Organism (ID)": "28901",
                "Taxonomic lineage": (
                    "Bacteria (domain), Pseudomonadota (phylum), Gammaproteobacteria (class), "
                    "Enterobacterales (order), Enterobacteriaceae (family), Salmonella (genus)"
                ),
                "Length": "120",
                "Annotation": "3.0",
            },
        ]
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)
        identities = resolve_node_identities(["WP_099999999.1"], mode="header_only")

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            # Default lca_taxonomy=False keeps best representative's exact taxonomy
            res_rep = fetch_database_metadata(
                identities,
                ["core", "taxonomy", "provenance"],
                lca_taxonomy=False,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(res_rep.columns["DB_Accession"]["values"][0], "P11111")
            self.assertEqual(res_rep.columns["Genus"]["values"][0], "Escherichia")
            self.assertEqual(res_rep.columns["Taxon_ID"]["values"][0], "83333")
            self.assertEqual(res_rep.columns["Organism"]["values"][0], "Escherichia coli (strain K12)")
            self.assertEqual(res_rep.columns["DB_Hit_Count"]["values"][0], 2.0)

            # lca_taxonomy=True keeps best functional representative, computes LCA taxonomy
            res_lca = fetch_database_metadata(
                identities,
                ["core", "taxonomy", "provenance"],
                lca_taxonomy=True,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(res_lca.columns["DB_Accession"]["values"][0], "P11111")
            self.assertEqual(res_lca.columns["Pfam"]["values"][0], "PF00194")
            self.assertEqual(res_lca.columns["Superkingdom"]["values"][0], "Bacteria")
            self.assertEqual(res_lca.columns["Phylum"]["values"][0], "Pseudomonadota")
            self.assertEqual(res_lca.columns["Family"]["values"][0], "Enterobacteriaceae")
            self.assertNotIn(0, res_lca.columns["Genus"]["values"])
            self.assertNotIn(0, res_lca.columns["Species"]["values"])
            self.assertNotIn(0, res_lca.columns["Taxon_ID"]["values"])
            self.assertEqual(res_lca.columns["Organism"]["values"][0], "Enterobacteriaceae (LCA)")

    def test_local_blastp_unmatched_rescue_and_missing_blast_warning(self):
        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Gene Names (primary)": "CA2",
            "Organism": "Homo sapiens (Human)",
            "Organism (ID)": "9606",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "260",
            "Annotation": "5.0",
            "Pfam": "PF00194;",
            "Domain [FT]": 'DOMAIN 25..248; /note="Carbonic anhydrase"',
        }]
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)

        headers = ["NovelMetagenomeSeq_1", "NovelLowIdentitySeq_2"]
        seqs = {
            "NovelMetagenomeSeq_1": "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKY",
            "NovelLowIdentitySeq_2": "MKTLLLTLVVVTIVCLDLGYTAAAAAAAAAAAAAAAAAAA",
        }
        identities = resolve_node_identities(headers, sequences_map=seqs, mode="header_only")
        self.assertEqual([i.db_namespace for i in identities], [NS_NONE, NS_NONE])

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Existing local FASTA gets auto-indexed with makeblastdb into blast_dbs/<hash>/
            ref_fasta = os.path.join(tmp, "local_refs.faa")
            Path(ref_fasta).write_text(">sp|P00918|CAH2_HUMAN\nMSHHWGYGKH\n", encoding="utf-8")
            self.assertEqual(resolve_local_blast_db_input(ref_fasta), ("fasta", os.path.abspath(ref_fasta)))

            ran_cmds: list[list[str]] = []
            seen_query_paths: list[str] = []

            class _FakePopen:
                def __init__(self, cmd, **kwargs):
                    ran_cmds.append(list(cmd))
                    self.returncode = 0
                    self._stdout = b""
                    self._stderr = b""
                    if cmd[0].endswith("makeblastdb"):
                        out_idx = cmd.index("-out") + 1
                        Path(cmd[out_idx] + ".pin").write_bytes(b"fake-index")
                    elif cmd[0].endswith("blastp"):
                        q_idx = cmd.index("-query") + 1
                        seen_query_paths.append(cmd[q_idx])
                        self.assert_query_exists = os.path.isfile(cmd[q_idx])
                        # Node 0 hits P00918 at 87.4% (>=40%); Node 1 hits at 28.0% (<40%, filtered out)
                        self._stdout = (
                            "node_0\tsp|P00918|CAH2_HUMAN\t87.4\t1e-45\t210.5\t95\n"
                            "node_1\tsp|P00918|CAH2_HUMAN\t28.0\t1e-10\t55.0\t70\n"
                        ).encode("utf-8")

                def communicate(self, timeout=None):
                    return self._stdout, self._stderr

                def terminate(self):
                    pass

                def wait(self, timeout=None):
                    return 0

            fake_exes = BlastExecutables("/fake/blastp", "/fake/makeblastdb", "mock")
            cache_path = os.path.join(tmp, "cache.sqlite3")
            with mock.patch("utilities.Database_Metadata_Client.find_executables", return_value=fake_exes), \
                    mock.patch("utilities.Database_Metadata_Client.subprocess.Popen", side_effect=_FakePopen):
                res = fetch_database_metadata(
                    identities,
                    ["core", "domains", "provenance"],
                    full_headers=headers,
                    sequences_map=seqs,
                    local_blast_db=ref_fasta,
                    blast_min_identity=40.0,
                    cache_path=cache_path,
                    http_client=http,
                )

            self.assertEqual(len(ran_cmds), 2)
            self.assertTrue(ran_cmds[0][0].endswith("makeblastdb"))
            self.assertTrue(ran_cmds[1][0].endswith("blastp"))
            # Temp query FASTA must be cleaned up in finally
            self.assertEqual(len(seen_query_paths), 1)
            self.assertFalse(os.path.exists(seen_query_paths[0]))
            # Node 0 rescued as local_blastp / homolog_87pct; Node 1 remains unmatched
            self.assertEqual(res.matched_nodes, 1)
            self.assertEqual(res.unmatched_nodes, 1)
            self.assertEqual(res.columns["DB_Accession"]["values"][0], "P00918")
            self.assertEqual(res.columns["Protein_Name"]["values"][0], "Carbonic anhydrase 2")
            self.assertEqual(res.columns["Domain_Architecture"]["values"][0], "Carbonic anhydrase")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][0], "local_blastp")
            self.assertEqual(res.columns["DB_Match_Status"]["values"][0], "homolog_87pct")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][1], "unmatched")

            # 2. Missing BLAST+ produces a clear non-fatal warning without breaking the fetch
            with mock.patch(
                "utilities.Database_Metadata_Client.find_executables",
                side_effect=BlastError("NCBI BLAST+ not found"),
            ):
                res_warn = fetch_database_metadata(
                    identities,
                    ["core", "provenance"],
                    full_headers=headers,
                    sequences_map=seqs,
                    local_blast_db=ref_fasta,
                    cache_path=cache_path,
                    http_client=http,
                )
            self.assertEqual(res_warn.matched_nodes, 0)
            self.assertTrue(any("BLAST+" in w for w in res_warn.warnings), res_warn.warnings)

            # 3. Nonexistent path fails validation cleanly
            with self.assertRaises(ValueError):
                resolve_local_blast_db_input(os.path.join(tmp, "does_not_exist.faa"))

    def test_cancellation_stops_fetch_promptly(self):
        api = _FakeDatabaseApi()
        api.delay_s = 0.05
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)
        identities = resolve_node_identities(["sp|P00918|CAH2_HUMAN"], mode="header_only")
        handle = JobHandle()
        handle.request()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(JobCancelled):
                fetch_database_metadata(
                    identities,
                    ["core"],
                    cache_path=os.path.join(tmp, "cache.sqlite3"),
                    http_client=http,
                    job=handle,
                )

    def test_stream_download_uses_dedicated_stream_timeout(self):
        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Organism": "Homo sapiens (Human)",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "260",
            "Annotation": "5.0",
        }]
        api.uniref_map[("UniRef90", "P00918")] = "UniRef90_P00918"
        api.uniref_map[("UniRef50", "P00918")] = "UniRef50_P00918"

        recorded_timeouts: list[tuple[str, float]] = []

        def recording_opener(request, timeout=None):
            path = urllib.parse.urlsplit(request.full_url).path
            recorded_timeouts.append((path, timeout))
            return api.opener(request, timeout=timeout)

        self.assertEqual(DEFAULT_HTTP_TIMEOUT_S, 45.0)
        self.assertEqual(DEFAULT_STREAM_HTTP_TIMEOUT_S, 120.0)
        http = PoliteHttpClient(opener=recording_opener, no_redirect_opener=recording_opener)
        identities = resolve_node_identities(["sp|P00918|CAH2_HUMAN"], mode="header_only")
        with tempfile.TemporaryDirectory() as tmp:
            res = fetch_database_metadata(
                identities,
                ["core", "uniref"],
                use_ncbi_fallback=False,
                cache_path=os.path.join(tmp, "cache.sqlite3"),
                http_client=http,
            )
        self.assertEqual(res.matched_nodes, 1)
        run_timeouts = [t for p, t in recorded_timeouts if p == "/idmapping/run"]
        status_timeouts = [t for p, t in recorded_timeouts if p.startswith("/idmapping/status/")]
        stream_timeouts = [t for p, t in recorded_timeouts if "/results/stream/" in p]
        self.assertTrue(run_timeouts)
        self.assertTrue(status_timeouts)
        self.assertEqual(len(stream_timeouts), 3)  # UniProtKB + UniRef90 + UniRef50
        self.assertTrue(all(t == DEFAULT_HTTP_TIMEOUT_S for t in run_timeouts), run_timeouts)
        self.assertTrue(all(t == DEFAULT_HTTP_TIMEOUT_S for t in status_timeouts), status_timeouts)
        self.assertTrue(all(t == DEFAULT_STREAM_HTTP_TIMEOUT_S for t in stream_timeouts), stream_timeouts)

    def test_partial_uniprot_chunk_timeout_preserves_succeeded_chunks_and_rescues_downstream(self):
        import utilities.Database_Metadata_Client as db_client

        api = _FakeDatabaseApi()
        seq_md5_node = "MKTLLLTLVVVTIVCLDLGYT"
        md5_hex = sequence_md5(seq_md5_node)

        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Organism": "Homo sapiens (Human)",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "260",
            "Annotation": "5.0",
        }]
        api.uniprot_rows[(NS_REFSEQ, "WP_000000001.1")] = [{
            "Entry": "Q11111",
            "Reviewed": "reviewed",
            "Protein names": "RefSeq enzyme 1",
            "Organism": "Escherichia coli",
            "Taxonomic lineage": "Bacteria (domain), Pseudomonadota (phylum)",
            "Length": "150",
            "Annotation": "5.0",
        }]
        # Timed-out RefSeq node 2 (no sequence) should be rescued by Stage 4 NCBI fallback
        api.ncbi_proteins["WP_000000002.1"] = {
            "caption": "WP_000000002",
            "accessionversion": "WP_000000002.1",
            "title": "rescued hydrolase [Escherichia coli]",
            "organism": "Escherichia coli",
            "taxid": 562,
            "slen": 180,
        }
        api.ncbi_taxonomy["562"] = (
            "Escherichia coli",
            "species",
            [("domain", "Bacteria"), ("phylum", "Pseudomonadota"), ("genus", "Escherichia")],
        )
        # Timed-out RefSeq node 3 (with sequence) should be rescued by Stage 2 UniParc MD5
        api.uniparc_entries[md5_hex] = {
            "uniParcId": "UPI0000777777",
            "uniProtKBAccessions": ["Q33333"],
            "commonTaxons": [],
            "sequence": {"length": len(seq_md5_node), "md5": md5_hex},
        }
        api.uniprot_rows[(NS_UNIPROT, "Q33333")] = [{
            "Entry": "Q33333",
            "Reviewed": "reviewed",
            "Protein names": "MD5 rescued enzyme 3",
            "Organism": "Bacillus subtilis",
            "Taxonomic lineage": "Bacteria (domain), Bacillota (phylum)",
            "Length": str(len(seq_md5_node)),
            "Annotation": "5.0",
        }]

        failing_refseqs = {"WP_000000002.1", "WP_000000003.1"}
        job_ids_by_jid: dict[str, list[str]] = {}

        def flaky_opener(request, timeout=15.0):
            parsed = urllib.parse.urlsplit(request.full_url)
            if parsed.path == "/idmapping/run":
                form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                ids = [x.strip() for x in form["ids"][0].split(",") if x.strip()]
                resp = api.opener(request, timeout=timeout)
                jid = json.loads(resp.read().decode("utf-8"))["jobId"]
                job_ids_by_jid[jid] = ids
                return _FakeHttpResponse(json.dumps({"jobId": jid}).encode("utf-8"))
            if "/results/stream/" in parsed.path:
                jid = parsed.path.rsplit("/", 1)[-1]
                if any(i in failing_refseqs for i in job_ids_by_jid.get(jid, ())):
                    raise TimeoutError("The read operation timed out")
            return api.opener(request, timeout=timeout)

        headers = [
            "sp|P00918|CAH2_HUMAN",
            "WP_000000001.1",
            "WP_000000002.1",
            "WP_000000003.1",
        ]
        seqs = {"WP_000000003.1": seq_md5_node}
        identities = resolve_node_identities(headers, sequences_map=seqs, mode="auto")
        http = PoliteHttpClient(opener=flaky_opener, no_redirect_opener=flaky_opener, max_retries=0)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            with mock.patch.object(db_client, "UNIPROT_EXTERNAL_CHUNK_SIZE", 1), \
                    mock.patch.object(db_client, "UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE", 1):
                res = fetch_database_metadata(
                    identities,
                    ["core", "taxonomy", "provenance"],
                    full_headers=headers,
                    sequences_map=seqs,
                    use_ncbi_fallback=True,
                    max_workers=2,
                    cache_path=cache_path,
                    http_client=http,
                )

            # All 4 nodes resolved: 2 direct UniProtKB + 1 NCBI fallback + 1 UniParc MD5 rescue!
            self.assertEqual(res.matched_nodes, 4)
            self.assertEqual(res.columns["DB_Accession"]["values"][0], "P00918")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][0], "uniprot_id")
            self.assertEqual(res.columns["DB_Accession"]["values"][1], "Q11111")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][1], "refseq_via_uniprot")
            self.assertEqual(res.columns["DB_Accession"]["values"][2], "WP_000000002.1")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][2], "ncbi_esummary")
            self.assertEqual(res.columns["Phylum"]["values"][2], "Pseudomonadota")
            self.assertEqual(res.columns["DB_Accession"]["values"][3], "Q33333")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][3], "uniparc_md5")
            self.assertTrue(
                any("RefSeq_Protein" in w and "2/3" in w for w in res.warnings),
                res.warnings,
            )

            # CRITICAL: timed-out RefSeq IDs must NOT be cached as empty misses in SQLite!
            cache = MetadataCache(cache_path)
            cached_refseq = cache.get_many(
                "uniprotkb", NS_REFSEQ, ["WP_000000001.1", "WP_000000002.1", "WP_000000003.1"]
            )
            self.assertIn("WP_000000001.1", cached_refseq)
            self.assertNotIn("WP_000000002.1", cached_refseq)
            self.assertNotIn("WP_000000003.1", cached_refseq)

    def test_adaptive_chunk_splitting_rescues_timed_out_chunk_and_skips_client_400(self):
        import utilities.Database_Metadata_Client as db_client

        api = _FakeDatabaseApi()
        refseq_ids = [f"WP_0000000{i:02d}.1" for i in range(1, 11)]
        for i, qid in enumerate(refseq_ids, 1):
            api.uniprot_rows[(NS_REFSEQ, qid)] = [{
                "Entry": f"P{i:05d}",
                "Reviewed": "reviewed",
                "Protein names": f"Protein {i}",
                "Organism": "Escherichia coli",
                "Taxonomic lineage": "Bacteria (domain), Pseudomonadota (phylum)",
                "Length": "100",
                "Annotation": "5.0",
            }]
            api.uniref_map[("UniRef90", f"P{i:05d}")] = f"UniRef90_P{i:05d}"

        submitted_sizes: list[int] = []
        persistent_fail_ids = set(refseq_ids[7:])  # IDs 8, 9, 10 stay failing down to min_split_size=4

        def splitting_opener(request, timeout=15.0):
            parsed = urllib.parse.urlsplit(request.full_url)
            if parsed.path == "/idmapping/run":
                form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                ids = [x.strip() for x in form["ids"][0].split(",") if x.strip()]
                submitted_sizes.append(len(ids))
                # Size 10 fails; size 5 right half fails (contains persistent_fail_ids); size 3 (IDs 8..10) fails
                if len(ids) > 5 or any(i in persistent_fail_ids for i in ids):
                    raise TimeoutError("timed out contacting UniProt")
            return api.opener(request, timeout=timeout)

        identities = resolve_node_identities(refseq_ids, mode="header_only")
        http = PoliteHttpClient(opener=splitting_opener, no_redirect_opener=splitting_opener, max_retries=0)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            with mock.patch.object(db_client, "UNIPROT_EXTERNAL_CHUNK_SIZE", 10), \
                    mock.patch.object(db_client, "UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE", 4):
                res = fetch_database_metadata(
                    identities,
                    ["core", "provenance"],
                    use_ncbi_fallback=False,
                    cache_path=cache_path,
                    http_client=http,
                )

            # Sequence of attempts: 10 (fail) -> 5 (ok: 1..5) + 5 (fail: 6..10) -> 2 (ok: 6..7) + 3 (fail, <=4)
            self.assertEqual(submitted_sizes, [10, 5, 5, 2, 3])
            self.assertEqual(res.matched_nodes, 7)
            self.assertEqual(res.unmatched_nodes, 3)
            for idx in range(7):
                self.assertEqual(res.columns["DB_Accession"]["values"][idx], f"P{idx + 1:05d}")
            self.assertTrue(any("3/10" in w for w in res.warnings), res.warnings)

            # Succeeded 7 IDs are persisted in SQLite; failed 3 IDs are NOT cached as empty misses!
            cache = MetadataCache(cache_path)
            cached = cache.get_many("uniprotkb", NS_REFSEQ, refseq_ids)
            self.assertEqual(set(cached.keys()), set(refseq_ids[:7]))

            # Re-running Fetch once network recovers queries ONLY the 3 previously failed IDs!
            retry_batches: list[list[str]] = []

            def healthy_opener(request, timeout=15.0):
                if urllib.parse.urlsplit(request.full_url).path == "/idmapping/run":
                    form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                    retry_batches.append([x.strip() for x in form["ids"][0].split(",") if x.strip()])
                return api.opener(request, timeout=timeout)

            http_ok = PoliteHttpClient(opener=healthy_opener, no_redirect_opener=healthy_opener, max_retries=0)
            res_retry = fetch_database_metadata(
                identities,
                ["core", "provenance"],
                use_ncbi_fallback=False,
                cache_path=cache_path,
                http_client=http_ok,
            )
            self.assertEqual(retry_batches, [refseq_ids[7:]])
            self.assertEqual(res_retry.cache_hits, 7)
            self.assertEqual(res_retry.network_queries, 3)
            self.assertEqual(res_retry.matched_nodes, 10)
            self.assertEqual(res_retry.warnings, [])

        # Adaptive splitting also works for UniRef mapping (10 -> 5 + 5 both succeed)
        uniref_sizes: list[int] = []

        def uniref_splitting_opener(request, timeout=15.0):
            if urllib.parse.urlsplit(request.full_url).path == "/idmapping/run":
                form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                ids = [x.strip() for x in form["ids"][0].split(",") if x.strip()]
                uniref_sizes.append(len(ids))
                if len(ids) > 5:
                    raise urllib.error.HTTPError(
                        request.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"busy")
                    )
            return api.opener(request, timeout=timeout)

        uniref_http = PoliteHttpClient(
            opener=uniref_splitting_opener, no_redirect_opener=uniref_splitting_opener, max_retries=0
        )
        uniref_provider = UniProtIdMappingProvider(uniref_http)
        ur_out = uniref_provider.map_uniprot_to_uniref(
            [f"P{i:05d}" for i in range(1, 11)],
            level="UniRef90",
            chunk_size=10,
            min_split_size=4,
        )
        self.assertEqual(uniref_sizes, [10, 5, 5])
        self.assertEqual(ur_out["P00001"], "UniRef90_P00001")
        self.assertEqual(ur_out["P00010"], "UniRef90_P00010")

        # HTTP 400 client error must NEVER trigger adaptive chunk splitting!
        bad_req_attempts = 0

        def http400_opener(request, timeout=15.0):
            nonlocal bad_req_attempts
            bad_req_attempts += 1
            raise urllib.error.HTTPError(
                request.full_url, 400, "Bad Request", {}, io.BytesIO(b"invalid from db")
            )

        bad_http = PoliteHttpClient(opener=http400_opener, no_redirect_opener=http400_opener, max_retries=0)
        bad_provider = UniProtIdMappingProvider(bad_http)
        chunk_errors: list[tuple[list[str], Exception]] = []
        bad_provider.map_to_uniprotkb(
            NS_REFSEQ,
            refseq_ids,
            chunk_size=10,
            min_split_size=2,
            on_chunk_error=lambda ids, err: chunk_errors.append((ids, err)),
        )
        self.assertEqual(bad_req_attempts, 1)
        self.assertEqual(len(chunk_errors), 1)
        self.assertEqual(chunk_errors[0][0], refseq_ids)

    def test_provider_batch_fault_isolation_and_legacy_reraise(self):
        import utilities.Database_Metadata_Client as db_client

        api = _FakeDatabaseApi()
        md5_1 = sequence_md5("MKTLLLTLVV")
        md5_2 = sequence_md5("MSHHWGYGKH")
        api.uniparc_entries[md5_2] = {
            "uniParcId": "UPI0000000002",
            "uniProtKBAccessions": ["P00918"],
            "commonTaxons": [],
            "sequence": {"length": 10, "md5": md5_2},
        }
        api.ncbi_proteins["WP_000000002.1"] = {
            "caption": "WP_000000002",
            "accessionversion": "WP_000000002.1",
            "title": "ok protein [Escherichia coli]",
            "organism": "Escherichia coli",
            "taxid": 562,
            "slen": 50,
        }
        api.ncbi_taxonomy["562"] = ("Escherichia coli", "species", [("domain", "Bacteria")])
        api.ncbi_genpept_xml["WP_000000002.1"] = (
            "<GBSeq><GBSeq_accession-version>WP_000000002.1</GBSeq_accession-version>"
            "<GBSeq_feature-table><GBFeature><GBFeature_key>CDS</GBFeature_key>"
            "<GBFeature_quals><GBQualifier><GBQualifier_name>gene</GBQualifier_name>"
            "<GBQualifier_value>okGene</GBQualifier_value></GBQualifier></GBFeature_quals>"
            "</GBFeature></GBSeq_feature-table></GBSeq>"
        )

        def first_batch_fails_opener(request, timeout=15.0):
            url = request.full_url
            body = request.data.decode("utf-8", errors="replace") if request.data else ""
            if md5_1 in url or "WP_000000001.1" in body or "id=999999" in body:
                raise TimeoutError("batch 1 timed out")
            return api.opener(request, timeout=timeout)

        http = PoliteHttpClient(
            opener=first_batch_fails_opener, no_redirect_opener=first_batch_fails_opener, max_retries=0
        )
        uniparc = UniParcChecksumProvider(http)
        ncbi = NcbiProteinProvider(http)

        with mock.patch.object(db_client, "UNIPARC_MD5_BATCH_SIZE", 1), \
                mock.patch.object(db_client, "NCBI_ESUMMARY_BATCH_SIZE", 1), \
                mock.patch.object(db_client, "NCBI_EFETCH_BATCH_SIZE", 1), \
                mock.patch.object(db_client, "NCBI_TAXONOMY_BATCH_SIZE", 1):
            # Legacy behavior (on_batch_error=None): re-raises
            with self.assertRaises(RuntimeError):
                uniparc.lookup_md5s([md5_1, md5_2])
            with self.assertRaises(RuntimeError):
                ncbi.lookup_proteins(["WP_000000001.1", "WP_000000002.1"])
            with self.assertRaises(RuntimeError):
                ncbi.lookup_genpept_xml(["WP_000000001.1", "WP_000000002.1"])
            with self.assertRaises(RuntimeError):
                ncbi.lookup_taxonomy(["999999", "562"])

            # Fault-isolated behavior (on_batch_error provided): keeps batch 2 and never emits batch 1 to on_batch_result
            md5_saved: dict[str, object] = {}
            md5_errs: list[list[str]] = []
            uniparc.lookup_md5s(
                [md5_1, md5_2],
                on_batch_result=lambda d, _done, _tot: md5_saved.update(d),
                on_batch_error=lambda ids, _err: md5_errs.append(ids),
            )
            self.assertEqual(md5_errs, [[md5_1]])
            self.assertNotIn(md5_1, md5_saved)
            self.assertIn(md5_2, md5_saved)

            ncbi_saved: dict[str, object] = {}
            ncbi_errs: list[list[str]] = []
            ncbi.lookup_proteins(
                ["WP_000000001.1", "WP_000000002.1"],
                on_batch_result=lambda d, _done, _tot: ncbi_saved.update(d),
                on_batch_error=lambda ids, _err: ncbi_errs.append(ids),
            )
            self.assertEqual(ncbi_errs, [["WP_000000001.1"]])
            self.assertNotIn("WP_000000001.1", ncbi_saved)
            self.assertIn("WP_000000002.1", ncbi_saved)

            gp_saved: dict[str, object] = {}
            gp_errs: list[list[str]] = []
            ncbi.lookup_genpept_xml(
                ["WP_000000001.1", "WP_000000002.1"],
                on_batch_result=lambda d, _done, _tot: gp_saved.update(d),
                on_batch_error=lambda ids, _err: gp_errs.append(ids),
            )
            self.assertEqual(gp_errs, [["WP_000000001.1"]])
            self.assertNotIn("WP_000000001.1", gp_saved)
            self.assertIn("WP_000000002.1", gp_saved)
            self.assertEqual(gp_saved["WP_000000002.1"]["gene"], "okGene")

            tax_saved: dict[str, object] = {}
            tax_errs: list[list[str]] = []
            ncbi.lookup_taxonomy(
                ["999999", "562"],
                on_batch_result=lambda d, _done, _tot: tax_saved.update(d),
                on_batch_error=lambda ids, _err: tax_errs.append(ids),
            )
            self.assertEqual(tax_errs, [["999999"]])
            self.assertNotIn("999999", tax_saved)
            self.assertIn("562", tax_saved)

            # JobCancelled must NEVER be swallowed by on_batch_error
            cancelled = JobHandle()
            cancelled.request()
            with self.assertRaises(JobCancelled):
                uniparc.lookup_md5s([md5_1], job=cancelled, on_batch_error=lambda ids, err: None)
            with self.assertRaises(JobCancelled):
                ncbi.lookup_proteins(["WP_000000001.1"], job=cancelled, on_batch_error=lambda ids, err: None)
            with self.assertRaises(JobCancelled):
                ncbi.lookup_genpept_xml(["WP_000000001.1"], job=cancelled, on_batch_error=lambda ids, err: None)
            with self.assertRaises(JobCancelled):
                ncbi.lookup_taxonomy(["562"], job=cancelled, on_batch_error=lambda ids, err: None)

    def test_total_failure_guard_raises_when_all_providers_fail(self):
        def offline_opener(request, timeout=15.0):
            raise TimeoutError("network unreachable")

        http = PoliteHttpClient(opener=offline_opener, no_redirect_opener=offline_opener, max_retries=0)
        headers = ["sp|P00918|CAH2_HUMAN", "WP_012345678.1"]
        identities = resolve_node_identities(headers, mode="header_only")

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            with self.assertRaises(RuntimeError) as ctx:
                fetch_database_metadata(
                    identities,
                    ["core", "provenance"],
                    use_ncbi_fallback=True,
                    cache_path=cache_path,
                    http_client=http,
                )
            msg = str(ctx.exception)
            self.assertIn("UniProtKB", msg)
            self.assertIn("NCBI", msg)

            # Once at least one cache hit exists, partial network failure returns cached data + warning!
            MetadataCache(cache_path).put_many("uniprotkb", NS_UNIPROT, {
                "P00918": [{
                    "Entry": "P00918",
                    "Reviewed": "reviewed",
                    "Protein names": "Carbonic anhydrase 2",
                    "Organism": "Homo sapiens (Human)",
                    "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
                    "Length": "260",
                    "Annotation": "5.0",
                }],
            })
            res = fetch_database_metadata(
                identities,
                ["core", "provenance"],
                use_ncbi_fallback=True,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(res.cache_hits, 1)
            self.assertEqual(res.matched_nodes, 1)
            self.assertEqual(res.columns["DB_Accession"]["values"][0], "P00918")
            self.assertTrue(res.warnings)

    def test_select_uniparc_uniprot_accessions_prioritization_and_caps(self):
        self.assertEqual(UNIPARC_MAX_ACCESSIONS_PER_ENTRY, 5)
        self.assertEqual(UNIPARC_LCA_MAX_ACCESSIONS_PER_ENTRY, 15)

        raw = [
            "A0A0000001",
            " A0A0000002 ",
            "A0A0000001",  # duplicate
            "",
            "A0A0000003",
            "Q12345-2",   # 6-char base accession with isoform suffix
            "A0A0000004",
            "P99999",     # 6-char Swiss-Prot-format accession
            "O11111",     # 6-char Swiss-Prot-format accession
            "A0A0000005",
        ]
        # 6-char accessions rank first (cached ahead of uncached within each tier)
        picked = select_uniparc_uniprot_accessions(
            raw,
            limit=5,
            cached_accessions={"O11111", "A0A0000004"},
        )
        self.assertEqual(picked, ["O11111", "Q12345-2", "P99999", "A0A0000004", "A0A0000001"])
        self.assertEqual(select_uniparc_uniprot_accessions(raw, limit=0), [])
        self.assertEqual(len(select_uniparc_uniprot_accessions(raw, limit=None)), 8)

        # MetadataCache.get_cached_ids honors non_empty_only and TTL expiration
        with tempfile.TemporaryDirectory() as tmp:
            cache = MetadataCache(os.path.join(tmp, "cache.sqlite3"), ttl_seconds=60.0)
            now = 1_000_000.0
            cache.put_many("uniprotkb", NS_UNIPROT, {
                "P99999": [{"Entry": "P99999"}],
                "A0A0000001": [],
            }, now=now)
            cache.put_many("uniprotkb", NS_UNIPROT, {
                "O11111": [{"Entry": "O11111"}],
            }, now=now - 120.0)
            self.assertEqual(
                cache.get_cached_ids(
                    "uniprotkb", NS_UNIPROT, ["P99999", "A0A0000001", "O11111", "MISSING"], now=now
                ),
                {"P99999", "A0A0000001"},
            )
            self.assertEqual(
                cache.get_cached_ids(
                    "uniprotkb",
                    NS_UNIPROT,
                    ["P99999", "A0A0000001", "O11111", "MISSING"],
                    non_empty_only=True,
                    now=now,
                ),
                {"P99999"},
            )

    def test_uniparc_md5_accession_cap_prioritizes_swissprot_preserves_hit_count_and_reuses_cache(self):
        api = _FakeDatabaseApi()
        seq_mixed = "MKTLLLTLVVVTIVCLDLGYTCONSERVEDSEQ"
        md5_mixed = sequence_md5(seq_mixed)
        trembl_acs = [f"A0A0000{i:03d}" for i in range(1, 26)]  # 25 TrEMBL accessions
        # Place the reviewed 6-char Swiss-Prot accession late (index 20) among 26 linked accessions
        mixed_linked = [*trembl_acs[:20], "P99999", *trembl_acs[20:]]
        self.assertEqual(len(mixed_linked), 26)

        api.uniparc_entries[md5_mixed] = {
            "uniParcId": "UPI0000999999",
            "uniProtKBAccessions": mixed_linked,
            "commonTaxons": [],
            "sequence": {"length": len(seq_mixed), "md5": md5_mixed},
        }
        api.uniprot_rows[(NS_UNIPROT, "P99999")] = [{
            "Entry": "P99999",
            "Reviewed": "reviewed",
            "Protein names": "Conserved bacterial hydrolase",
            "Gene Names (primary)": "hydB",
            "Organism": "Escherichia coli (strain K12)",
            "Organism (ID)": "83333",
            "Taxonomic lineage": (
                "Bacteria (domain), Pseudomonadota (phylum), Gammaproteobacteria (class), "
                "Enterobacterales (order), Enterobacteriaceae (family), Escherichia (genus)"
            ),
            "Length": str(len(seq_mixed)),
            "Annotation": "5.0",
        }]
        for ac in trembl_acs:
            api.uniprot_rows[(NS_UNIPROT, ac)] = [{
                "Entry": ac,
                "Reviewed": "unreviewed",
                "Protein names": "Uncharacterized hydrolase",
                "Organism": "Salmonella enterica",
                "Organism (ID)": "28901",
                "Taxonomic lineage": (
                    "Bacteria (domain), Pseudomonadota (phylum), Gammaproteobacteria (class), "
                    "Enterobacterales (order), Enterobacteriaceae (family), Salmonella (genus)"
                ),
                "Length": str(len(seq_mixed)),
                "Annotation": "2.0",
            }]

        submitted_uniprot_batches: list[list[str]] = []

        def tracking_opener(request, timeout=15.0):
            if urllib.parse.urlsplit(request.full_url).path == "/idmapping/run":
                form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                if form.get("from", [""])[0] == NS_UNIPROT:
                    submitted_uniprot_batches.append(
                        [x.strip() for x in form["ids"][0].split(",") if x.strip()]
                    )
            return api.opener(request, timeout=timeout)

        headers = ["CustomRedundantSeq_01"]
        seqs = {"CustomRedundantSeq_01": seq_mixed}
        identities = resolve_node_identities(headers, sequences_map=seqs, mode="auto")
        self.assertEqual(identities[0].db_namespace, NS_UNIPARC_MD5)
        http = PoliteHttpClient(opener=tracking_opener, no_redirect_opener=tracking_opener)

        # 1. Default mode (lca_taxonomy=False): caps at 5, pulls late P99999, keeps DB_Hit_Count=26,
        #    and emits clear "UniProtKB via UniParc MD5" / "accessions" progress messages.
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            events: list[tuple[str, int, int, str]] = []
            res = fetch_database_metadata(
                identities,
                ["core", "taxonomy", "provenance"],
                use_ncbi_fallback=False,
                lca_taxonomy=False,
                cache_path=cache_path,
                http_client=http,
                progress_callback=lambda st, c, t, m: events.append((st, c, t, m)),
            )
            self.assertEqual(len(submitted_uniprot_batches), 1)
            self.assertEqual(len(submitted_uniprot_batches[0]), UNIPARC_MAX_ACCESSIONS_PER_ENTRY)
            self.assertEqual(submitted_uniprot_batches[0][0], "P99999")
            self.assertEqual(res.matched_nodes, 1)
            self.assertEqual(res.columns["DB_Accession"]["values"][0], "P99999")
            self.assertEqual(res.columns["Reviewed"]["values"][0], "Swiss-Prot")
            self.assertEqual(res.columns["DB_Match_Method"]["values"][0], "uniparc_md5")
            self.assertEqual(res.columns["DB_Hit_Count"]["values"][0], 26.0)
            md5_stage_msgs = [m for st, _c, _t, m in events if st == "uniprot_from_md5"]
            self.assertTrue(
                any("UniProtKB via UniParc MD5" in m and "accessions" in m for m in md5_stage_msgs),
                md5_stage_msgs,
            )

            # 2. Warm re-run reuses the 5 cached accessions with zero UniProtKB network requests.
            submitted_uniprot_batches.clear()
            res_warm = fetch_database_metadata(
                identities,
                ["core", "taxonomy", "provenance"],
                use_ncbi_fallback=False,
                lca_taxonomy=False,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(submitted_uniprot_batches, [])
            self.assertEqual(res_warm.network_queries, 0)
            self.assertEqual(res_warm.columns["DB_Accession"]["values"][0], "P99999")
            self.assertEqual(res_warm.columns["DB_Hit_Count"]["values"][0], 26.0)

        # 3. LCA mode (lca_taxonomy=True): raises per-entry cap to 15 (still <26), computes LCA, preserves DB_Hit_Count=26.
        with tempfile.TemporaryDirectory() as tmp:
            submitted_uniprot_batches.clear()
            res_lca = fetch_database_metadata(
                identities,
                ["core", "taxonomy", "provenance"],
                use_ncbi_fallback=False,
                lca_taxonomy=True,
                cache_path=os.path.join(tmp, "lca_cache.sqlite3"),
                http_client=http,
            )
            self.assertEqual(len(submitted_uniprot_batches), 1)
            self.assertEqual(len(submitted_uniprot_batches[0]), UNIPARC_LCA_MAX_ACCESSIONS_PER_ENTRY)
            self.assertEqual(submitted_uniprot_batches[0][0], "P99999")
            self.assertEqual(res_lca.columns["DB_Accession"]["values"][0], "P99999")
            self.assertEqual(res_lca.columns["Organism"]["values"][0], "Enterobacteriaceae (LCA)")
            self.assertEqual(res_lca.columns["DB_Hit_Count"]["values"][0], 26.0)

        # 4. Pre-cached late TrEMBL accessions are reused without extra network calls when no 6-char
        #    accession exists, while an uncached 6-char Swiss-Prot accession still wins a slot when present.
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "prewarmed.sqlite3")
            late_five = trembl_acs[20:25]
            MetadataCache(cache_path).put_many(
                "uniprotkb",
                NS_UNIPROT,
                {ac: api.uniprot_rows[(NS_UNIPROT, ac)] for ac in late_five},
            )
            # 4a. Mixed entry: P99999 still queried (only 1 accession!) + 4 cached late TrEMBLs reused
            submitted_uniprot_batches.clear()
            res_mixed = fetch_database_metadata(
                identities,
                ["core", "provenance"],
                use_ncbi_fallback=False,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(submitted_uniprot_batches, [["P99999"]])
            self.assertEqual(res_mixed.columns["DB_Accession"]["values"][0], "P99999")
            self.assertEqual(res_mixed.columns["DB_Hit_Count"]["values"][0], 26.0)

            # 4b. All-TrEMBL entry: all 5 slots satisfied from the pre-warmed late TrEMBL cache -> 0 UniProtKB calls!
            seq_trembl_only = "MKTLLLTLVVVTIVCLDLGYTTREMBLONLYSEQ"
            md5_trembl = sequence_md5(seq_trembl_only)
            api.uniparc_entries[md5_trembl] = {
                "uniParcId": "UPI0000888888",
                "uniProtKBAccessions": trembl_acs,
                "commonTaxons": [],
                "sequence": {"length": len(seq_trembl_only), "md5": md5_trembl},
            }
            identities_tr = resolve_node_identities(
                ["CustomTremblOnly_01"],
                sequences_map={"CustomTremblOnly_01": seq_trembl_only},
                mode="auto",
            )
            submitted_uniprot_batches.clear()
            res_tr = fetch_database_metadata(
                identities_tr,
                ["core", "provenance"],
                use_ncbi_fallback=False,
                cache_path=cache_path,
                http_client=http,
            )
            self.assertEqual(submitted_uniprot_batches, [])
            self.assertEqual(res_tr.matched_nodes, 1)
            self.assertIn(res_tr.columns["DB_Accession"]["values"][0], late_five)
            self.assertEqual(res_tr.columns["DB_Hit_Count"]["values"][0], 25.0)

    def test_pure_modules_have_no_qt_vispy_or_direct_kegg_brenda_urls(self):
        pure_files = (
            SRC / "utilities" / "Database_Identity.py",
            SRC / "utilities" / "Database_Metadata_Client.py",
            SRC / "utilities" / "Database_Metadata_Normalize.py",
            SRC / "Metadata_Core.py",
            SRC / "Metadata_Fetch.py",
        )
        forbidden = ("PySide6", "vispy", "web_ui", "commands", "requests", "httpx", "Bio")
        for path in pure_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith(forbidden),
                            f"Forbidden import {alias.name} in {path.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith(forbidden),
                        f"Forbidden import {node.module} in {path.name}",
                    )
            self.assertNotIn("rest.kegg.jp", source.lower())
            self.assertNotIn("brenda-enzymes.org", source.lower())

    def test_structure_prediction_has_no_web_ui_import_and_shares_sequence_constants(self):
        from utilities import Sequence_Utils
        from web_ui.esmfold import residue_layers

        source = (SRC / "tools" / "tool_helpers" / "Structure_Prediction.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("web_ui"), f"Forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("web_ui"), f"Forbidden import {node.module}")
        self.assertIs(residue_layers.STANDARD_LETTERS, Sequence_Utils.STANDARD_LETTERS)
        self.assertIs(residue_layers.THREE_TO_ONE, Sequence_Utils.THREE_TO_ONE)


class MetadataCoreMergeAndBackendTests(unittest.TestCase):
    def _make_viewer(self, headers, seqs=None):
        n = len(headers)
        viewer = SimpleNamespace(
            n_nodes=n,
            full_headers=list(headers),
            sequences_map=dict(seqs or {}),
            visible_mask=np.ones(n, dtype=bool),
            selected_indices=[],
            metadata={
                "Length": {"type": "number", "values": np.array([10.0] * n, dtype=np.float64)},
                "Organism": {"type": "text", "values": np.array(["Manual Organism"] + [""] * (n - 1), dtype=object)},
            },
            position_history=[],
            hud_displays={},
            meta_display_prop=None,
            events=[],
        )
        viewer._save_state = lambda: viewer.position_history.append(
            {k: {"type": v["type"], "values": v["values"].copy()} for k, v in viewer.metadata.items()}
        )
        viewer.broadcast_event = lambda ev: viewer.events.append(ev)
        viewer.broadcast_metadata_state = lambda: viewer.events.append({"type": "state_updated"})
        return viewer

    def test_apply_metadata_columns_conflict_policies_atomic_undo_and_roundtrip(self):
        viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN", "sp|Q9Y261|FOXA2_HUMAN"])
        cols = {
            "Organism": {"type": "text", "values": {0: "Homo sapiens", 1: "Homo sapiens"}},
            "Phylum": {"type": "text", "values": {0: "Chordata", 1: "Chordata"}},
            "Annotation_Score": {"type": "number", "values": {0: 5.0, 1: 4.0}},
        }

        # fill_blanks: keeps existing manual edit on row 0, fills blank row 1, adds new columns in 1 undo step
        res = apply_metadata_columns(viewer, cols, conflict_policy="fill_blanks")
        self.assertTrue(res["changed"])
        self.assertEqual(len(viewer.position_history), 1)
        self.assertEqual(viewer.metadata["Organism"]["values"][0], "Manual Organism")
        self.assertEqual(viewer.metadata["Organism"]["values"][1], "Homo sapiens")
        self.assertEqual(viewer.metadata["Phylum"]["values"][0], "Chordata")
        self.assertEqual(viewer.metadata["Annotation_Score"]["values"][0], 5.0)

        # Re-applying identical fill_blanks is a no-op with NO extra undo snapshot!
        res_noop = apply_metadata_columns(viewer, cols, conflict_policy="fill_blanks")
        self.assertFalse(res_noop["changed"])
        self.assertEqual(len(viewer.position_history), 1)

        # skip policy leaves existing columns alone
        res_skip = apply_metadata_columns(
            viewer, {"Organism": {"type": "text", "values": {0: "Changed"}}}, conflict_policy="skip"
        )
        self.assertFalse(res_skip["changed"])
        self.assertEqual(res_skip["skipped_columns"], ["Organism"])
        self.assertEqual(viewer.metadata["Organism"]["values"][0], "Manual Organism")

        # overwrite policy replaces matched row 0
        res_ow = apply_metadata_columns(
            viewer, {"Organism": {"type": "text", "values": {0: "Homo sapiens"}}}, conflict_policy="overwrite"
        )
        self.assertTrue(res_ow["changed"])
        self.assertEqual(viewer.metadata["Organism"]["values"][0], "Homo sapiens")

        # Round-trip via meta download -> meta upload
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "fetched.csv")
            with mock.patch("Command_Engine.print_help"), \
                    mock.patch("Command_Engine.command_artifact"), \
                    mock.patch("Command_Engine.command_succeeded"), \
                    mock.patch("Command_Engine.command_failed") as failed:
                self.assertTrue(download_metadata(viewer, csv_path))
                failed.assert_not_called()
                viewer2 = self._make_viewer(viewer.full_headers)
                viewer2.metadata = {}
                upload_metadata(viewer2, [csv_path])
                failed.assert_not_called()
                self.assertIn("Phylum", viewer2.metadata)
                self.assertIn("Annotation_Score", viewer2.metadata)
                self.assertEqual(viewer2.metadata["Phylum"]["values"][0], "Chordata")
                self.assertEqual(viewer2.metadata["Annotation_Score"]["values"][0], 5.0)

    def test_meta_backend_preview_status_fetch_and_cancel(self):
        from web_ui.meta import meta_backend
        from web_ui.Plugin_Manager import WebPluginRegistry

        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": 'Carbonic anhydrase 2 ("CA-II" 5\'-test)',
            "Gene Names (primary)": "CA2",
            "Organism": "Homo sapiens (Human)",
            "Organism (ID)": "9606",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "10",
            "Fragment": "",
            "Annotation": "5.0",
            "Proteomes": "UP000005640",
            "Pfam": "PF00194;",
        }]
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)

        viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN", "CustomSeq_2"], {"sp|P00918|CAH2_HUMAN": "MSHHWGYGKH"})
        registry = WebPluginRegistry(viewer)
        meta_backend.register_backend(registry, viewer)
        self.assertIn("start_database_fetch", registry.actions)
        self.assertIn("cancel_database_fetch", registry.actions)
        self.assertIn(("GET", meta_backend.DB_STATUS_ROUTE), registry.api_routes)
        self.assertIn(("POST", meta_backend.DB_PREVIEW_ROUTE), registry.api_routes)

        # GET /api/meta/db_status
        st_code, st_payload = meta_backend.handle_db_status(viewer)
        self.assertEqual(st_code, 200)
        self.assertEqual(st_payload["total_nodes"], 2)
        self.assertTrue(len(st_payload["field_groups"]) >= 6)

        # POST /api/meta/db_preview
        req = SimpleNamespace(body=json.dumps({"scope": "all", "mode": "auto"}).encode("utf-8"))
        pv_code, pv_payload = meta_backend.handle_db_preview(viewer, req)
        self.assertEqual(pv_code, 200)
        self.assertEqual(pv_payload["preview"]["resolvable_nodes"], 1)
        self.assertEqual(pv_payload["preview"]["unmatched_nodes"], 1)

        # Run fetch on fallback background thread and wait for db_fetch_finished SSE
        with tempfile.TemporaryDirectory() as tmp, mock.patch("Command_Engine.print_help"):
            started = meta_backend.handle_start_database_fetch(
                viewer,
                {
                    "scope": "all",
                    "mode": "auto",
                    "field_groups": ["core", "provenance"],
                    "conflict_policy": "fill_blanks",
                },
                http_client=http,
                cache_path=os.path.join(tmp, "cache.sqlite3"),
            )
            self.assertTrue(started)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if any(ev.get("type") == "db_fetch_finished" for ev in viewer.events):
                    break
                time.sleep(0.02)
            finished = [ev for ev in viewer.events if ev.get("type") == "db_fetch_finished"]
            self.assertEqual(len(finished), 1, viewer.events)
            self.assertEqual(finished[0]["result"]["matched_nodes"], 1)
            self.assertEqual(viewer.metadata["Pfam"]["values"][0], "PF00194")
            self.assertEqual(viewer.metadata["DB_Match_Method"]["values"][0], "uniprot_id")

    def test_sequence_first_falls_back_to_cropped_header_and_tags_cropped_domain(self):
        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": 'Carbonic anhydrase 2 ("CA-II" 5\'-test)',
            "Gene Names (primary)": "CA2",
            "Organism": "Homo sapiens (Human)",
            "Organism (ID)": "9606",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "260",
            "Fragment": "",
            "Annotation": "5.0",
            "Proteomes": "UP000005640",
            "Pfam": "PF00194;",
        }]
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)
        headers = ["P00918/15-245"]
        seqs = {"P00918/15-245": "M" * 230}
        identities = resolve_node_identities(headers, sequences_map=seqs, mode="sequence_first")
        with tempfile.TemporaryDirectory() as tmp:
            res = fetch_database_metadata(
                identities,
                ["core", "provenance"],
                full_headers=headers,
                sequences_map=seqs,
                cache_path=os.path.join(tmp, "cache.sqlite3"),
                http_client=http,
            )
        self.assertEqual(res.matched_nodes, 1)
        self.assertEqual(res.columns["DB_Accession"]["values"][0], "P00918")
        self.assertEqual(res.columns["DB_Match_Method"]["values"][0], "uniprot_id")
        self.assertEqual(res.columns["DB_Match_Status"]["values"][0], "cropped_domain")

    def test_single_flight_guard_and_inflight_cancel_broadcast_cancelled_event(self):
        from web_ui.meta import meta_backend

        gate = threading.Event()
        entered = threading.Event()

        def slow_opener(request, timeout=15.0):
            entered.set()
            gate.wait(5.0)
            return _FakeHttpResponse(json.dumps({"jobId": "slow1"}).encode("utf-8"))

        http = PoliteHttpClient(opener=slow_opener, no_redirect_opener=slow_opener)
        viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN"])

        with tempfile.TemporaryDirectory() as tmp, mock.patch("Command_Engine.print_help"):
            self.assertTrue(meta_backend.handle_start_database_fetch(
                viewer,
                {"scope": "all", "mode": "header_only", "field_groups": ["core"]},
                http_client=http,
                cache_path=os.path.join(tmp, "cache.sqlite3"),
            ))
            self.assertTrue(entered.wait(2.0))
            # Second concurrent fetch is refused cleanly
            self.assertFalse(meta_backend.handle_start_database_fetch(
                viewer,
                {"scope": "all", "mode": "header_only", "field_groups": ["core"]},
                http_client=http,
                cache_path=os.path.join(tmp, "cache.sqlite3"),
            ))
            self.assertTrue(any(ev.get("type") == "db_fetch_error" for ev in viewer.events))
            # Cancel while in flight and unblock opener
            self.assertTrue(meta_backend.handle_cancel_database_fetch(viewer))
            gate.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if any(ev.get("type") == "db_fetch_cancelled" for ev in viewer.events):
                    break
                time.sleep(0.02)
            self.assertTrue(any(ev.get("type") == "db_fetch_cancelled" for ev in viewer.events), viewer.events)
            self.assertFalse(meta_backend._db_fetch_state(viewer).snapshot()["running"])

    def test_meta_html_exposes_fetch_from_db_dialog_and_attribution(self):
        html = (SRC / "web_ui" / "meta" / "meta.html").read_text(encoding="utf-8")
        self.assertIn('id="db-fetch-btn"', html)
        self.assertIn('id="db-fetch-modal"', html)
        self.assertIn('/api/meta/db_preview', html)
        self.assertIn('/api/meta/db_cache_clear', html)
        self.assertIn('action: "start_database_fetch"', html)
        self.assertIn('action: "cancel_database_fetch"', html)
        self.assertIn('id="db-status-pct"', html)
        self.assertIn('id="db-verify-seq"', html)
        self.assertIn('id="db-ncbi-api-key"', html)
        self.assertIn('id="db-cache-stats"', html)
        self.assertIn('id="db-cache-clear-btn"', html)
        self.assertIn('ssn_ncbi_api_key', html)
        self.assertIn('id="db-ncbi-efetch"', html)
        self.assertIn('id="db-lca-taxonomy"', html)
        self.assertIn('id="db-local-blast-db"', html)
        self.assertIn('CC BY 4.0', html)
        self.assertIn('MD5', html)

    def test_cache_clear_endpoint_status_preview_and_409_while_running(self):
        from web_ui.meta import meta_backend
        from web_ui.Plugin_Manager import WebPluginRegistry

        viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN"])
        registry = WebPluginRegistry(viewer)
        meta_backend.register_backend(registry, viewer)
        self.assertIn(("POST", meta_backend.DB_CACHE_CLEAR_ROUTE), registry.api_routes)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            # Initially empty cache reported in db_status and db_preview
            code, st = meta_backend.handle_db_status(viewer, cache_path=cache_path)
            self.assertEqual(code, 200)
            self.assertEqual(st["cache"]["entry_count"], 0)
            self.assertEqual(st["cache"]["size_bytes"], 0)
            self.assertFalse(os.path.exists(cache_path))

            # Populate fast cache entry only
            MetadataCache(cache_path).put_many("uniprotkb", NS_UNIPROT, {"P00918": [{"Entry": "P00918"}]})
            req_fast = SimpleNamespace(body=json.dumps({"scope": "all", "mode": "header_only", "verify_sequences": False}).encode("utf-8"))
            req_seq = SimpleNamespace(body=json.dumps({"scope": "all", "mode": "header_only", "verify_sequences": True}).encode("utf-8"))
            pv_code1, pv1 = meta_backend.handle_db_preview(viewer, req_fast, cache_path=cache_path)
            pv_code2, pv2 = meta_backend.handle_db_preview(viewer, req_seq, cache_path=cache_path)
            self.assertEqual((pv_code1, pv_code2), (200, 200))
            self.assertEqual(pv1["preview"]["cached_queries"], 1)
            self.assertEqual(pv2["preview"]["cached_queries"], 0)
            self.assertEqual(pv1["cache"]["entry_count"], 1)

            # While a fetch is running, POST /api/meta/db_cache_clear refuses with HTTP 409!
            state = meta_backend._db_fetch_state(viewer)
            self.assertTrue(state.try_begin())
            try:
                busy_code, busy_payload = meta_backend.handle_db_cache_clear(viewer, cache_path=cache_path)
                self.assertEqual(busy_code, 409)
                self.assertIn("error", busy_payload)
                self.assertEqual(busy_payload["cache"]["entry_count"], 1)
            finally:
                state.finish()

            # Once idle, cache clear succeeds with HTTP 200 and empties the SQLite cache
            ok_code, ok_payload = meta_backend.handle_db_cache_clear(viewer, cache_path=cache_path)
            self.assertEqual(ok_code, 200)
            self.assertEqual(ok_payload["deleted"], 1)
            self.assertEqual(ok_payload["cache"]["entry_count"], 0)
            self.assertEqual(ok_payload["cache"]["size_bytes"], 0)

    def test_ncbi_api_key_forwarded_to_ncbi_and_never_leaked(self):
        from web_ui.meta import meta_backend

        api = _FakeDatabaseApi()
        api.ncbi_proteins["WP_012345678.1"] = {
            "caption": "WP_012345678",
            "accessionversion": "WP_012345678.1",
            "title": "hydrolase [Escherichia coli]",
            "organism": "Escherichia coli",
            "taxid": 562,
            "slen": 12,
        }
        api.ncbi_taxonomy["562"] = (
            "Escherichia coli",
            "species",
            [("domain", "Bacteria"), ("phylum", "Pseudomonadota")],
        )
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)
        viewer = self._make_viewer(["WP_012345678.1"], {"WP_012345678.1": "A" * 12})
        secret_key = "SUPER_SECRET_NCBI_KEY_98765"
        printed_messages: list[str] = []

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("Command_Engine.print_help", side_effect=lambda _v, m, **_kw: printed_messages.append(str(m))):
            started = meta_backend.handle_start_database_fetch(
                viewer,
                {
                    "scope": "all",
                    "mode": "header_only",
                    "field_groups": ["core", "provenance"],
                    "use_ncbi_fallback": True,
                    "ncbi_api_key": secret_key,
                },
                http_client=http,
                cache_path=os.path.join(tmp, "cache.sqlite3"),
            )
            self.assertTrue(started)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if any(ev.get("type") == "db_fetch_finished" for ev in viewer.events):
                    break
                time.sleep(0.02)

        # Key MUST have been sent to NCBI E-utilities
        ncbi_bodies = [body for _m, url, body in api.requests if "eutils.ncbi.nlm.nih.gov" in url]
        self.assertGreaterEqual(len(ncbi_bodies), 2)
        self.assertTrue(all(f"api_key={secret_key}" in body for body in ncbi_bodies), ncbi_bodies)

        # Key MUST NEVER appear in metadata, SSE events, or Console/printed messages
        for col, entry in viewer.metadata.items():
            self.assertNotIn(secret_key, col)
            for val in entry["values"]:
                self.assertNotIn(secret_key, str(val))
        self.assertNotIn(secret_key, json.dumps(viewer.events))
        self.assertNotIn(secret_key, " ".join(printed_messages))

    def test_meta_backend_validates_local_blast_db_path_at_launch(self):
        from web_ui.meta import meta_backend

        viewer = self._make_viewer(["NovelSeq_1"], {"NovelSeq_1": "MSHHWGYGKH"})
        started = meta_backend.handle_start_database_fetch(
            viewer,
            {
                "scope": "all",
                "mode": "header_only",
                "field_groups": ["core"],
                "local_blast_db": "C:/nonexistent_path_for_test/missing_db.faa",
            },
        )
        self.assertFalse(started)
        self.assertTrue(any(ev.get("type") == "db_fetch_error" for ev in viewer.events))

    def test_http_status_and_preview_use_bridge_and_never_mutate_viewer_sequences_map(self):
        import Metadata_Fetch
        from web_ui.meta import meta_backend

        bridge_calls = []

        class _FakeBridge:
            def call(self, fn):
                bridge_calls.append(threading.get_ident())
                return fn()

        viewer = self._make_viewer(["CustomSeq_1"], seqs={})
        viewer.web_server = SimpleNamespace(inspection_bridge=_FakeBridge())

        with tempfile.TemporaryDirectory() as tmp:
            fasta_path = os.path.join(tmp, "nodes.fasta")
            Path(fasta_path).write_text(">CustomSeq_1\nMSHHWGYGKH\n", encoding="utf-8")
            cache_path = os.path.join(tmp, "cache.sqlite3")
            outcomes = {}

            def _worker_http_calls():
                code_s, payload_s = meta_backend.handle_db_status(viewer, cache_path=cache_path)
                req = SimpleNamespace(body=json.dumps({"scope": "all", "mode": "auto"}).encode("utf-8"))
                code_p, payload_p = meta_backend.handle_db_preview(viewer, req, cache_path=cache_path)
                outcomes["status"] = (code_s, payload_s)
                outcomes["preview"] = (code_p, payload_p)

            with mock.patch.object(Metadata_Fetch.cfg, "NODE_FASTA_FILE", fasta_path, create=True):
                worker = threading.Thread(target=_worker_http_calls)
                worker.start()
                worker.join(timeout=5.0)
                self.assertFalse(worker.is_alive())

        self.assertEqual(len(bridge_calls), 2)
        self.assertEqual(viewer.sequences_map, {}, "HTTP worker must never mutate viewer.sequences_map")
        self.assertEqual(outcomes["status"][0], 200)
        self.assertTrue(outcomes["status"][1]["sequences_available"])
        self.assertEqual(outcomes["preview"][0], 200)
        self.assertTrue(outcomes["preview"][1]["sequences_available"])
        self.assertEqual(outcomes["preview"][1]["preview"]["resolvable_nodes"], 1)

    def test_live_http_db_status_and_preview_marshal_reads_onto_qt_thread(self):
        from PySide6.QtWidgets import QApplication
        from web_ui import Web_Server
        from web_ui.meta import meta_backend
        from web_ui.Plugin_Manager import WebPluginRegistry

        app = QApplication.instance() or QApplication([])
        gui_tid = threading.get_ident()
        observed_read_tids = []

        viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN"], {"sp|P00918|CAH2_HUMAN": "MSHHWGYGKH"})
        registry = WebPluginRegistry(viewer)
        meta_backend.register_backend(registry, viewer)
        viewer.web_plugin_registry = registry

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"SSN_VIEWER_SESSION_DIR": tmp}):
            server = Web_Server.start_server(viewer, preferred_port=0)
            self.addCleanup(Web_Server.stop_server, server)
            viewer.web_server = server

            real_call = server.inspection_bridge.call

            def _recording_call(callback, *, timeout=None):
                def _wrapped():
                    observed_read_tids.append(threading.get_ident())
                    return callback()
                return real_call(_wrapped, timeout=timeout)

            port = int(server.server_address[1])
            outcomes = {}

            def _client():
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{meta_backend.DB_STATUS_ROUTE}", timeout=10) as resp:
                        outcomes["status"] = (resp.status, json.loads(resp.read().decode("utf-8")))
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{meta_backend.DB_PREVIEW_ROUTE}",
                        data=json.dumps({"scope": "all", "mode": "auto"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        outcomes["preview"] = (resp.status, json.loads(resp.read().decode("utf-8")))
                except Exception as error:
                    outcomes["error"] = error

            with mock.patch.object(server.inspection_bridge, "call", side_effect=_recording_call):
                client_thread = threading.Thread(target=_client)
                client_thread.start()
                deadline = time.monotonic() + 10.0
                while client_thread.is_alive() and time.monotonic() < deadline:
                    app.processEvents()
                    client_thread.join(0.01)
                client_thread.join(0.1)
                self.assertFalse(client_thread.is_alive())

        self.assertNotIn("error", outcomes)
        self.assertEqual(outcomes["status"][0], 200)
        self.assertEqual(outcomes["preview"][0], 200)
        self.assertEqual(outcomes["preview"][1]["preview"]["resolvable_nodes"], 1)
        self.assertEqual(observed_read_tids, [gui_tid, gui_tid])

    def test_start_database_fetch_cancellation_does_not_commit_partial_metadata(self):
        import Metadata_Fetch
        import utilities.Database_Metadata_Client as db_client

        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_GENBANK, "KAI9460880.1")] = [{
            "Entry": "A0A1111111",
            "Reviewed": "unreviewed",
            "Protein names": "Barwin-like endoglucanase",
            "Organism": "Lactarius psammicola",
            "Taxonomic lineage": "Eukaryota (domain), Fungi (kingdom)",
            "Length": "101",
            "Annotation": "2.0",
        }]
        api.uniprot_rows[(NS_GENBANK, "KAK7613448.1")] = [{
            "Entry": "A0A2222222",
            "Reviewed": "unreviewed",
            "Protein names": "Rare lipoprotein A",
            "Organism": "Phyllosticta paracitricarpa",
            "Taxonomic lineage": "Eukaryota (domain), Fungi (kingdom)",
            "Length": "82",
            "Annotation": "2.0",
        }]
        viewer = self._make_viewer(["KAI9460880.1|barwin", "KAK7613448.1|rlpA"])
        original_keys = set(viewer.metadata.keys())

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(db_client, "UNIPROT_EXTERNAL_CHUNK_SIZE", 1), \
                mock.patch("Command_Engine.print_help"):
            cache_path = os.path.join(tmp, "cache.sqlite3")

            def cancelling_opener(request, timeout=15.0):
                if urllib.parse.urlsplit(request.full_url).path == "/idmapping/run":
                    form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                    ids = [x.strip() for x in form["ids"][0].split(",") if x.strip()]
                    if ids == ["KAK7613448.1"]:
                        wait_end = time.monotonic() + 3.0
                        while time.monotonic() < wait_end:
                            if MetadataCache(cache_path).count_cached([("uniprotkb", NS_GENBANK, "KAI9460880.1")]) == 1:
                                break
                            time.sleep(0.01)
                        Metadata_Fetch.cancel_database_fetch(viewer)
                        raise JobCancelled("User cancelled on chunk 2")
                return api.opener(request, timeout=timeout)

            http = PoliteHttpClient(opener=cancelling_opener, no_redirect_opener=cancelling_opener, max_retries=0)
            started, _msg = Metadata_Fetch.start_database_fetch(
                viewer,
                {
                    "scope": "all",
                    "mode": "header_only",
                    "field_groups": ["core", "provenance"],
                    "use_ncbi_fallback": False,
                },
                http_client=http,
                cache_path=cache_path,
            )
            self.assertTrue(started)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if any(ev.get("type") in ("db_fetch_cancelled", "db_fetch_finished", "db_fetch_error") for ev in viewer.events):
                    break
                time.sleep(0.02)

            self.assertTrue(any(ev.get("type") == "db_fetch_cancelled" for ev in viewer.events), viewer.events)
            self.assertFalse(any(ev.get("type") == "db_fetch_finished" for ev in viewer.events), viewer.events)
            # viewer.metadata MUST remain untouched on user cancellation!
            self.assertEqual(set(viewer.metadata.keys()), original_keys)
            self.assertEqual(len(viewer.position_history), 0)
            # Chunk 1 was still safely cached to SQLite for fast resume!
            cached = MetadataCache(cache_path).get_many("uniprotkb", NS_GENBANK, ["KAI9460880.1", "KAK7613448.1"])
            self.assertIn("KAI9460880.1", cached)
            self.assertNotIn("KAK7613448.1", cached)

    def test_start_database_fetch_partial_timeout_commits_once_and_reports_warnings(self):
        import Metadata_Fetch
        import utilities.Database_Metadata_Client as db_client
        from utilities.Localization import display_text

        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Organism": "Homo sapiens (Human)",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "260",
            "Annotation": "5.0",
            "Pfam": "PF00194;",
        }]
        api.ncbi_proteins["WP_012345678.1"] = {
            "caption": "WP_012345678",
            "accessionversion": "WP_012345678.1",
            "title": "zinc-dependent hydrolase [Escherichia coli]",
            "organism": "Escherichia coli",
            "taxid": 562,
            "slen": 150,
        }
        api.ncbi_taxonomy["562"] = (
            "Escherichia coli",
            "species",
            [("domain", "Bacteria"), ("phylum", "Pseudomonadota")],
        )

        def partial_timeout_opener(request, timeout=15.0):
            if urllib.parse.urlsplit(request.full_url).path == "/idmapping/run":
                form = urllib.parse.parse_qs(request.data.decode("utf-8"))
                if form["from"][0] == NS_REFSEQ:
                    raise TimeoutError("UniProt RefSeq mapping timed out")
            return api.opener(request, timeout=timeout)

        http = PoliteHttpClient(
            opener=partial_timeout_opener, no_redirect_opener=partial_timeout_opener, max_retries=0
        )
        viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN", "WP_012345678.1"])
        printed_messages: list[object] = []

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(db_client, "UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE", 1), \
                mock.patch("Command_Engine.print_help", side_effect=lambda _v, m, **_kw: printed_messages.append(m)):
            cache_path = os.path.join(tmp, "cache.sqlite3")
            started, _msg = Metadata_Fetch.start_database_fetch(
                viewer,
                {
                    "scope": "all",
                    "mode": "header_only",
                    "field_groups": ["core", "provenance"],
                    "conflict_policy": "fill_blanks",
                    "use_ncbi_fallback": True,
                },
                http_client=http,
                cache_path=cache_path,
            )
            self.assertTrue(started)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if any(ev.get("type") == "db_fetch_finished" for ev in viewer.events):
                    break
                time.sleep(0.02)

        finished = [ev for ev in viewer.events if ev.get("type") == "db_fetch_finished"]
        self.assertEqual(len(finished), 1, viewer.events)
        result = finished[0]["result"]
        self.assertEqual(result["matched_nodes"], 2)
        self.assertTrue(result["warnings"], result)
        self.assertTrue(any("RefSeq_Protein" in w for w in result["warnings"]), result["warnings"])

        # Committed in ONE single undoable step with both UniProtKB and rescued NCBI rows
        self.assertEqual(len(viewer.position_history), 1)
        self.assertEqual(viewer.metadata["DB_Accession"]["values"][0], "P00918")
        self.assertEqual(viewer.metadata["Pfam"]["values"][0], "PF00194")
        self.assertEqual(viewer.metadata["DB_Accession"]["values"][1], "WP_012345678.1")
        self.assertEqual(viewer.metadata["DB_Match_Method"]["values"][1], "ncbi_esummary")

        # Console output includes both summary, partial-results hint, and warning details
        self.assertEqual(len(printed_messages), 1)
        console_text = str(printed_messages[0])
        self.assertIn("Database metadata fetched: matched 2/2 nodes", console_text)
        self.assertIn("Partial results were applied (1 warning)", console_text)
        self.assertIn("re-run Fetch to reuse cached hits and retry only failed IDs", console_text)
        self.assertIn("Warning:", console_text)
        self.assertIn("RefSeq_Protein", console_text)
        self.assertEqual(display_text(printed_messages[0]), console_text)


class MetaFetchCliTests(unittest.TestCase):
    def _make_viewer(self, headers, seqs=None, selected=None):
        n = len(headers)
        viewer = SimpleNamespace(
            n_nodes=n,
            full_headers=list(headers),
            sequences_map=dict(seqs or {}),
            visible_mask=np.ones(n, dtype=bool),
            selected_indices=list(selected or ()),
            metadata={
                "Length": {"type": "number", "values": np.array([10.0] * n, dtype=np.float64)},
                "Custom_AC": {"type": "text", "values": np.array(["P00918"] * n, dtype=object)},
            },
            position_history=[],
            hud_displays={},
            meta_display_prop=None,
            events=[],
        )
        viewer._save_state = lambda: viewer.position_history.append(
            {k: {"type": v["type"], "values": v["values"].copy()} for k, v in viewer.metadata.items()}
        )
        viewer.broadcast_event = lambda ev: viewer.events.append(ev)
        viewer.broadcast_metadata_state = lambda: viewer.events.append({"type": "state_updated"})
        return viewer

    def test_parse_fetch_args_defaults_flags_aliases_and_errors(self):
        from commands import meta as meta_command

        params, show_help = meta_command.parse_fetch_args([])
        self.assertFalse(show_help)
        self.assertEqual(params["scope"], "all")
        self.assertEqual(params["mode"], "auto")
        self.assertIsNone(params["field_groups"])
        self.assertEqual(params["conflict_policy"], "fill_blanks")
        self.assertTrue(params["use_ncbi_fallback"])
        self.assertTrue(params["use_ncbi_efetch"])
        self.assertFalse(params["lca_taxonomy"])
        self.assertFalse(params["bypass_cache"])
        self.assertFalse(params["verify_sequences"])
        self.assertIsNone(params["ncbi_api_key"])
        self.assertIsNone(params["local_blast_db"])
        self.assertIsNone(params["blast_min_identity"])
        self.assertIsNone(params["blast_max_evalue"])

        for help_arg in (["help"], ["--help"], ["-h"], ["selected", "--help"]):
            _p, is_help = meta_command.parse_fetch_args(help_arg)
            self.assertTrue(is_help, help_arg)

        params2, _ = meta_command.parse_fetch_args([
            "selected",
            "--groups", "core,taxonomy,function",
            "--mode", "sequence",
            "--policy", "overwrite",
            "--no-ncbi",
            "--no-ncbi-efetch",
            "--lca",
            "--local-blast-db", '"C:/My', 'DB/refs.faa"',
            "--blast-min-identity", "55.5",
            "--blast-max-evalue", "1e-10",
            "--refresh",
            "--verify-seq",
            "--ncbi-api-key", "KEY_ABC",
        ])
        self.assertEqual(params2["scope"], "selected")
        self.assertEqual(params2["field_groups"], ["core", "taxonomy", "function"])
        self.assertEqual(params2["mode"], "sequence_first")
        self.assertEqual(params2["conflict_policy"], "overwrite")
        self.assertFalse(params2["use_ncbi_fallback"])
        self.assertFalse(params2["use_ncbi_efetch"])
        self.assertTrue(params2["lca_taxonomy"])
        self.assertEqual(params2["local_blast_db"], "C:/My DB/refs.faa")
        self.assertEqual(params2["blast_min_identity"], 55.5)
        self.assertEqual(params2["blast_max_evalue"], 1e-10)
        self.assertTrue(params2["bypass_cache"])
        self.assertTrue(params2["verify_sequences"])
        self.assertEqual(params2["ncbi_api_key"], "KEY_ABC")

        # --lca-taxonomy long alias & inline = syntax
        params_lca, _ = meta_command.parse_fetch_args([
            "--lca-taxonomy", "--local-blast-db=refs.faa", "--blast-min-identity=100", "--blast-max-evalue=0.01",
        ])
        self.assertTrue(params_lca["lca_taxonomy"])
        self.assertEqual(params_lca["local_blast_db"], "refs.faa")
        self.assertEqual(params_lca["blast_min_identity"], 100.0)
        self.assertEqual(params_lca["blast_max_evalue"], 0.01)

        # Friendly aliases & --groups all
        params_all, _ = meta_command.parse_fetch_args([
            "--scope=selected", "--groups=all", "--mode=sequence_first", "--policy=fill_blanks",
        ])
        self.assertEqual(params_all["scope"], "selected")
        self.assertEqual(len(params_all["field_groups"]), len(FIELD_GROUPS))
        self.assertEqual(params_all["mode"], "sequence_first")
        self.assertEqual(params_all["conflict_policy"], "fill_blanks")

        # --column implies --mode column and rejoins quoted whitespace tokens
        params_col, _ = meta_command.parse_fetch_args(["--column", '"UniProt', 'ID"'])
        self.assertEqual(params_col["mode"], "column")
        self.assertEqual(params_col["column_name"], "UniProt ID")

        # --delimiter / --token / --regex imply --mode custom
        params_custom, _ = meta_command.parse_fetch_args(["--delimiter", "_", "--token", "2", "--regex", '"([A-Z]+)"'])
        self.assertEqual(params_custom["mode"], "custom")
        self.assertEqual(params_custom["custom_delimiter"], "_")
        self.assertEqual(params_custom["custom_token_index"], 2)
        self.assertEqual(params_custom["custom_regex"], "([A-Z]+)")

        # Invalid forms raise ValueError cleanly
        for bad in (
            ["--unknown-flag"],
            ["--scope", "visible"],
            ["--groups", "nonexistent_group"],
            ["--mode", "invalid_mode"],
            ["--policy", "merge"],
            ["--token", "not_an_int"],
            ["--mode", "header", "--column", "Custom_AC"],
            ["--mode", "auto", "--delimiter", "|"],
            ["--refresh=true"],
            ["--no-ncbi-efetch=true"],
            ["--lca=true"],
            ["--lca-taxonomy=1"],
            ["--ncbi-api-key"],
            ["--local-blast-db"],
            ["--blast-min-identity"],
            ["--blast-min-identity", "0"],
            ["--blast-min-identity", "-5"],
            ["--blast-min-identity", "100.1"],
            ["--blast-min-identity", "nan"],
            ["--blast-min-identity", "abc"],
            ["--blast-max-evalue"],
            ["--blast-max-evalue", "0"],
            ["--blast-max-evalue", "-1e-5"],
            ["--blast-max-evalue", "inf"],
            ["--blast-max-evalue", "abc"],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    meta_command.parse_fetch_args(bad)

    def test_meta_fetch_policy_catalog_and_help_text(self):
        from desktop.Command_Metadata import agent_policy
        from desktop.Viewer_Inspection import command_catalog
        from commands import meta as meta_command

        self.assertEqual(agent_policy("meta fetch"), "approve")
        self.assertEqual(agent_policy("meta fetch selected --groups all"), "approve")

        catalog_entry = command_catalog("meta")["commands"][0]
        action_choices = [c["value"] for c in catalog_entry["arguments"][0]["choices"]]
        self.assertIn("fetch", action_choices)
        self.assertIn("meta fetch [options]", catalog_entry["syntax"])
        self.assertIs(catalog_entry["background_work"], True)
        all_catalog = {entry["command"]: entry for entry in command_catalog()["commands"]}
        self.assertIs(all_catalog["meta"]["background_work"], True)

        buf = io.StringIO()
        viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN"])
        with mock.patch("sys.stdout", buf), \
                mock.patch.object(meta_command, "register") as reg_mock, \
                mock.patch.object(meta_command, "start_database_fetch") as fetch_mock, \
                mock.patch("Command_Engine.command_succeeded") as ok_mock, \
                mock.patch("Command_Engine.command_failed") as fail_mock:
            meta_command.run(viewer, ["fetch", "help"])
        reg_mock.assert_not_called()
        fetch_mock.assert_not_called()
        fail_mock.assert_not_called()
        ok_mock.assert_called_once()
        help_text = buf.getvalue()
        self.assertIn("--verify-seq", help_text)
        self.assertIn("--ncbi-api-key", help_text)
        self.assertIn("--no-ncbi-efetch", help_text)
        self.assertIn("--lca-taxonomy", help_text)
        self.assertIn("--local-blast-db", help_text)
        self.assertIn("--blast-min-identity", help_text)
        self.assertIn("--blast-max-evalue", help_text)

    def test_meta_fetch_executes_headless_end_to_end_and_reports_outcomes(self):
        from commands import meta as meta_command
        from web_ui.meta import meta_backend

        api = _FakeDatabaseApi()
        seq = "MSHHWGYGKH"
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Gene Names (primary)": "CA2",
            "Organism": "Homo sapiens (Human)",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": str(len(seq)),
            "Annotation": "5.0",
            "Pfam": "PF00194;",
            "Sequence": seq,
        }]
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)
        viewer = self._make_viewer(
            ["sp|P00918|CAH2_HUMAN", "UnmatchedNode"],
            {"sp|P00918|CAH2_HUMAN": seq},
            selected=[0],
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.sqlite3")
            real_start = meta_backend.start_database_fetch

            def _injected_start(v, data):
                return real_start(v, data, http_client=http, cache_path=cache_path)

            with mock.patch.object(meta_command, "start_database_fetch", side_effect=_injected_start), \
                    mock.patch("Command_Engine.print_help"), \
                    mock.patch("Command_Engine.command_succeeded") as ok_mock, \
                    mock.patch("Command_Engine.command_failed") as fail_mock:
                meta_command.run(viewer, [
                    "fetch", "selected", "--groups", "core,provenance", "--verify-seq", "--no-ncbi",
                ])
                ok_mock.assert_called_once()
                fail_mock.assert_not_called()

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if any(ev.get("type") == "db_fetch_finished" for ev in viewer.events):
                        break
                    time.sleep(0.02)

            self.assertEqual(viewer.metadata["DB_Accession"]["values"][0], "P00918")
            self.assertEqual(viewer.metadata["DB_Match_Status"]["values"][0], "exact_seq")
            # Node 1 was outside the 'selected' scope so it remains blank
            self.assertEqual(viewer.metadata["DB_Accession"]["values"][1], "")

        # Bad option reports command_failed cleanly without opening dialogs
        with mock.patch("Command_Engine.print_help"), \
                mock.patch("Command_Engine.command_succeeded") as ok_mock, \
                mock.patch("Command_Engine.command_failed") as fail_mock:
            meta_command.run(viewer, ["fetch", "--bogus"])
            ok_mock.assert_not_called()
            fail_mock.assert_called_once()

    def test_meta_cli_works_when_web_plugin_is_removed_and_fetch_does_not_register_gui(self):
        import importlib.util
        import Metadata_Fetch

        api = _FakeDatabaseApi()
        api.uniprot_rows[(NS_UNIPROT, "P00918")] = [{
            "Entry": "P00918",
            "Reviewed": "reviewed",
            "Protein names": "Carbonic anhydrase 2",
            "Organism": "Homo sapiens (Human)",
            "Taxonomic lineage": "Eukaryota (domain), Chordata (phylum)",
            "Length": "10",
            "Annotation": "5.0",
        }]
        http = PoliteHttpClient(opener=api.opener, no_redirect_opener=api.opener)

        # Load commands/meta.py fresh while web_ui.meta is blocked.
        with mock.patch.dict(sys.modules, {"web_ui.meta": None, "web_ui.meta.meta_backend": None, "web_ui.meta.plugin": None}):
            spec = importlib.util.spec_from_file_location("commands_meta_isolated", SRC / "commands" / "meta.py")
            isolated_meta = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(isolated_meta)

            orig_mouse_press = mock.Mock()
            viewer = self._make_viewer(["sp|P00918|CAH2_HUMAN"], {"sp|P00918|CAH2_HUMAN": "MSHHWGYGKH"})
            viewer.add_console_button = mock.Mock()
            viewer.on_mouse_press = orig_mouse_press
            viewer.sidebar_buttons_to_persist = []
            viewer.selected_node_idx = 0

            class _FakeHud:
                def __init__(self):
                    self.visible = False
                    self.shown = []

                def show(self, text):
                    self.visible = True
                    self.shown.append(text)

                def hide(self):
                    self.visible = False

            viewer.hud_displays = {"meta_display": _FakeHud()}

            with tempfile.TemporaryDirectory() as tmp:
                csv_in = os.path.join(tmp, "in.csv")
                Path(csv_in).write_text(",Trait\n,text\nsp|P00918|CAH2_HUMAN,Alpha\n", encoding="utf-8")
                cache_path = os.path.join(tmp, "cache.sqlite3")
                real_start = Metadata_Fetch.start_database_fetch

                def _injected_start(v, data):
                    return real_start(v, data, http_client=http, cache_path=cache_path)

                with mock.patch.object(isolated_meta.cfg, "METADATA_DIR", tmp, create=True), \
                        mock.patch.object(isolated_meta, "start_database_fetch", side_effect=_injected_start), \
                        mock.patch("Command_Engine.print_help"), \
                        mock.patch("Command_Engine.command_artifact"), \
                        mock.patch("Command_Engine.command_succeeded") as ok_mock, \
                        mock.patch("Command_Engine.command_failed") as fail_mock, \
                        mock.patch("sys.stdout", io.StringIO()):
                    isolated_meta.run(viewer, ["help"])
                    isolated_meta.run(viewer, ["upload", csv_in])
                    self.assertIn("Trait", viewer.metadata)
                    isolated_meta.run(viewer, ["show", "Trait"])
                    self.assertEqual(viewer.meta_display_prop, "Trait")
                    isolated_meta.run(viewer, ["download", "exported.csv"])
                    self.assertTrue(os.path.isfile(os.path.join(tmp, "exported.csv")))
                    isolated_meta.run(viewer, ["delete", "Trait"])
                    self.assertNotIn("Trait", viewer.metadata)
                    isolated_meta.run(viewer, ["fetch", "--groups", "core,provenance", "--no-ncbi"])
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if any(ev.get("type") == "db_fetch_finished" for ev in viewer.events):
                            break
                        time.sleep(0.02)
                    self.assertEqual(viewer.metadata["DB_Accession"]["values"][0], "P00918")
                    fail_mock.assert_not_called()
                    self.assertEqual(ok_mock.call_count, 6)

                    # Opening or registering the removed web UI fails cleanly with a clear error message.
                    isolated_meta.run(viewer, [])
                    isolated_meta.run(viewer, ["--register-only"])
                    self.assertEqual(fail_mock.call_count, 2)
                    for call in fail_mock.call_args_list:
                        self.assertIn("not available", str(call.args[1]))

            # None of the CLI operations (including meta fetch) touched GUI registration or hooks.
            viewer.add_console_button.assert_not_called()
            self.assertIs(viewer.on_mouse_press, orig_mouse_press)
            self.assertEqual(viewer.sidebar_buttons_to_persist, [])

    def test_default_cache_paths_honor_config_database_metadata_dir(self):
        import EMAPSSN_Config as cfg
        from utilities.Database_Metadata_Client import (
            default_blast_db_cache_dir,
            default_cache_db_path,
            default_database_metadata_dir,
        )

        with tempfile.TemporaryDirectory() as tmp:
            # Explicit cache_root argument still overrides config
            self.assertEqual(
                default_cache_db_path(cache_root=tmp),
                os.path.abspath(os.path.join(tmp, "Database_Metadata", "cache.sqlite3")),
            )
            self.assertEqual(
                default_blast_db_cache_dir(cache_root=tmp),
                os.path.abspath(os.path.join(tmp, "Database_Metadata", "blast_dbs")),
            )

            # $cache_file$ alias resolves dynamically through cfg.CACHE_FILE_DIR
            with mock.patch.object(cfg, "CACHE_FILE_DIR", tmp), \
                    mock.patch.object(cfg, "DATABASE_METADATA_DIR", os.path.join("$cache_file$", "Database_Metadata")):
                self.assertEqual(
                    default_database_metadata_dir(),
                    os.path.abspath(os.path.join(tmp, "Database_Metadata")),
                )
                self.assertEqual(
                    default_cache_db_path(),
                    os.path.abspath(os.path.join(tmp, "Database_Metadata", "cache.sqlite3")),
                )
                self.assertEqual(
                    default_blast_db_cache_dir(),
                    os.path.abspath(os.path.join(tmp, "Database_Metadata", "blast_dbs")),
                )

            # Direct custom absolute DATABASE_METADATA_DIR is honored directly
            custom_dir = os.path.join(tmp, "shared_db_cache")
            with mock.patch.object(cfg, "DATABASE_METADATA_DIR", custom_dir):
                self.assertEqual(
                    default_cache_db_path(),
                    os.path.abspath(os.path.join(custom_dir, "cache.sqlite3")),
                )
                self.assertEqual(
                    default_blast_db_cache_dir(),
                    os.path.abspath(os.path.join(custom_dir, "blast_dbs")),
                )

            # Standalone import fallback when EMAPSSN_Config is unavailable
            with mock.patch.dict(sys.modules, {"EMAPSSN_Config": None}):
                self.assertEqual(
                    default_cache_db_path(),
                    os.path.abspath(os.path.join("Cache_Files", "Database_Metadata", "cache.sqlite3")),
                )


if __name__ == "__main__":
    unittest.main()
