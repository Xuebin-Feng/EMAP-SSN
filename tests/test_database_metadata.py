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
from utilities.Database_Metadata_Client import (  # noqa: E402
    MetadataCache,
    PoliteHttpClient,
    UNIPROT_EXTERNAL_CHUNK_SIZE,
    UNIPROT_IDMAP_CHUNK_SIZE,
    fetch_database_metadata,
    uniprot_chunk_size,
)
from utilities.Database_Metadata_Normalize import (  # noqa: E402
    FIELD_GROUPS,
    VALID_PROPERTY_NAME_RE,
    evaluate_match_status,
    parse_ncbi_lineage_pairs,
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
        self.calls: list[tuple[str, str]] = []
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
        # NCBI taxonomy XML nodes keyed by taxid -> (sci_name, own_rank, [(rank, name), ...])
        self.ncbi_taxonomy: dict[str, tuple[str, str, list[tuple[str, str]]]] = {}

        # Optional error/throttle injection
        self.transient_429_remaining = 0
        self.delay_s = 0.0

    def opener(self, request, timeout=15.0):
        url = request.full_url
        method = "POST" if request.data is not None else "GET"
        self.calls.append((method, url))
        if self.delay_s > 0:
            time.sleep(self.delay_s)

        if self.transient_429_remaining > 0:
            self.transient_429_remaining -= 1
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
            self._job_counter += 1
            jid = f"job{self._job_counter}"
            self._jobs[jid] = {"from": from_db, "to": to_db, "ids": ids, "polls": 0}
            return _FakeHttpResponse(json.dumps({"jobId": jid}).encode("utf-8"))

        # 2. UniProt ID Mapping: status (first poll RUNNING, second poll 303 redirect)
        if path.startswith("/idmapping/status/"):
            jid = path.rsplit("/", 1)[-1]
            info = self._jobs[jid]
            info["polls"] += 1
            if info["polls"] == 1:
                return _FakeHttpResponse(json.dumps({"jobStatus": "RUNNING"}).encode("utf-8"))
            if info["to"] == "UniProtKB":
                loc = f"https://rest.uniprot.org/idmapping/uniprotkb/results/{jid}"
            else:
                loc = f"https://rest.uniprot.org/idmapping/uniref/results/{jid}"
            raise urllib.error.HTTPError(
                url, 303, "See Other", {"Location": loc}, io.BytesIO(b"")
            )

        # 3. UniProtKB streamed TSV results (gzipped!)
        if path.startswith("/idmapping/uniprotkb/results/stream/"):
            jid = path.rsplit("/", 1)[-1]
            info = self._jobs[jid]
            cols = [
                "From", "Entry", "Reviewed", "Protein names", "Gene Names (primary)",
                "Organism", "Organism (ID)", "Taxonomic lineage", "Length", "Fragment",
                "Annotation", "Proteomes", "EC number", "Pfam", "InterPro", "Gene3D",
                "SUPFAM", "PROSITE", "Gene Ontology (biological process)",
                "Gene Ontology (molecular function)", "Gene Ontology (cellular component)",
                "Pathway", "Catalytic activity", "KEGG", "Rhea ID", "PDB", "AlphaFoldDB", "UniParc",
            ]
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
            info = self._jobs[jid]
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

        # 7. NCBI Taxonomy efetch XML
        if path.endswith("/efetch.fcgi"):
            form = urllib.parse.parse_qs(request.data.decode("utf-8"))
            ids = [x.strip() for x in form["id"][0].split(",") if x.strip()]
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
        self.assertEqual(UNIPROT_IDMAP_CHUNK_SIZE, 5_000)
        self.assertEqual(UNIPROT_EXTERNAL_CHUNK_SIZE, 1_000)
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

    def test_pure_modules_have_no_qt_vispy_or_direct_kegg_brenda_urls(self):
        pure_files = (
            SRC / "utilities" / "Database_Identity.py",
            SRC / "utilities" / "Database_Metadata_Client.py",
            SRC / "utilities" / "Database_Metadata_Normalize.py",
            SRC / "Metadata_Core.py",
        )
        for path in pure_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith(("PySide6", "vispy", "requests", "httpx", "Bio")),
                            f"Forbidden import {alias.name} in {path.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith(("PySide6", "vispy", "requests", "httpx", "Bio")),
                        f"Forbidden import {node.module} in {path.name}",
                    )
            self.assertNotIn("rest.kegg.jp", source.lower())
            self.assertNotIn("brenda-enzymes.org", source.lower())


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
        from web_ui import meta_backend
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
        from web_ui import meta_backend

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
        html = (SRC / "web_ui" / "meta.html").read_text(encoding="utf-8")
        self.assertIn('id="db-fetch-btn"', html)
        self.assertIn('id="db-fetch-modal"', html)
        self.assertIn('/api/meta/db_preview', html)
        self.assertIn('action: "start_database_fetch"', html)
        self.assertIn('action: "cancel_database_fetch"', html)
        self.assertIn('id="db-status-pct"', html)
        self.assertIn('CC BY 4.0', html)
        self.assertIn('MD5', html)


if __name__ == "__main__":
    unittest.main()
