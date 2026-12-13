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

"""Layer 2 — Pure-stdlib database metadata providers, polite HTTP, and SQLite cache.

Fetches protein annotations from public REST APIs using Python's standard
library only (no ``requests``, ``httpx``, or ``biopython``):

- **UniProtKB ID Mapping** (``rest.uniprot.org/idmapping``) — CC BY 4.0
- **UniParc Exact-Sequence MD5 Search** (``rest.uniprot.org/uniparc/search``) — CC BY 4.0
- **NCBI E-utilities Protein & Taxonomy** (``eutils.ncbi.nlm.nih.gov``) — Public Domain

Never queries KEGG or BRENDA APIs directly (commercial-use restrictions);
KEGG/Rhea identifiers are only surfaced passively from UniProtKB cross-references.
Never reads FASTA headers directly; operates strictly on Layer 1
``ResolvedIdentity`` objects and delegates normalization to Layer 3.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_futures
from contextlib import contextmanager
from dataclasses import dataclass, field
import gzip
import hashlib
import http.client
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from utilities.BLAST_Executables import BlastError, blast_environment, find_executables
from utilities.Database_Identity import (
    NS_GENBANK,
    NS_NONE,
    NS_PDB,
    NS_REFSEQ,
    NS_UNIPARC,
    NS_UNIPARC_MD5,
    NS_UNIPROT,
    ResolvedIdentity,
    clean_protein_sequence,
    lookup_node_sequence,
    parse_identifier,
)
from utilities.Database_Metadata_Normalize import (
    UNIPROT_CORE_FIELDS,
    UNIPROT_GROUP_EXTRA_FIELDS,
    build_normalized_columns,
    normalize_ncbi_record,
    normalize_uniparc_only_record,
    normalize_uniprot_record,
    select_best_uniprot_record,
    validate_field_groups,
)
from utilities.Job_Cancellation import JobCancelled


UNIPROT_API_BASE = "https://rest.uniprot.org"
NCBI_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

DEFAULT_USER_AGENT = "EMAP-SSN/1.0 (+https://github.com/Xuebin-Feng/EMAP-SSN)"
NCBI_TOOL_NAME = "EMAP-SSN"
NCBI_CONTACT_EMAIL = "emap-ssn-users@github.com"

# Full UniProtKB field set requested once per accession so cached entries
# satisfy every field group immediately on subsequent runs.
UNIPROT_ALL_FIELDS: tuple[str, ...] = tuple(dict.fromkeys([
    *UNIPROT_CORE_FIELDS,
    *(f for extra in UNIPROT_GROUP_EXTRA_FIELDS.values() for f in extra),
]))
UNIPROT_ALL_FIELDS_WITH_SEQUENCE: tuple[str, ...] = (*UNIPROT_ALL_FIELDS, "sequence")
UNIPROT_CACHE_PROVIDER = "uniprotkb"
UNIPROT_SEQ_CACHE_PROVIDER = "uniprotkb_seq"


def uniprot_cache_provider(verify_sequences: bool = False) -> str:
    """Return the SQLite cache provider namespace for UniProtKB rows."""
    return UNIPROT_SEQ_CACHE_PROVIDER if verify_sequences else UNIPROT_CACHE_PROVIDER

# Batching & retry constants
# Direct UniProtKB/UniRef mapping runs in chunks of 2,000; external namespaces
# (GenBank CDS, RefSeq, PDB, UniParc) run in chunks of 500 so UniProt's backend
# stalls far less frequently, progress updates steadily, and completed chunks
# persist to the SQLite cache incrementally. Timed-out chunks adaptively halve
# down to UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE before isolating failures.
UNIPROT_IDMAP_CHUNK_SIZE = 2_000
UNIPROT_EXTERNAL_CHUNK_SIZE = 500
UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE = 100
UNIPARC_MD5_BATCH_SIZE = 40
# Cap per-UniParc MD5 accession expansion so highly redundant sequences (which
# can link to 50-500+ TrEMBL accessions per UniParc entry) do not multiply
# Stage 2 UniProtKB query volume unnecessarily.
UNIPARC_MAX_ACCESSIONS_PER_ENTRY = 5
UNIPARC_LCA_MAX_ACCESSIONS_PER_ENTRY = 15
NCBI_ESUMMARY_BATCH_SIZE = 200
NCBI_EFETCH_BATCH_SIZE = 100
NCBI_TAXONOMY_BATCH_SIZE = 200
DEFAULT_UNIPROT_MAX_WORKERS = 2
DEFAULT_BLAST_MIN_IDENTITY = 40.0
DEFAULT_BLAST_MAX_EVALUE = 1e-5
DEFAULT_HTTP_TIMEOUT_S = 45.0
DEFAULT_STREAM_HTTP_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_POLL_TIMEOUT_S = 600.0

_BLAST_DB_INDEX_SUFFIXES = (".pin", ".pal", ".pdb")
_BLAST_DB_CHECK_SUFFIXES = (".pin", ".pal", ".pdb", ".00.pin")
_INT_TOKEN_RE = re.compile(r"\d+")
_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(\d{3})\b")


def _is_splittable_uniprot_error(error: BaseException) -> bool:
    """Return True when a UniProt mapping failure is transient/size-sensitive and worth splitting."""
    if isinstance(error, JobCancelled):
        return False
    cause = getattr(error, "__cause__", None)
    for exc in (error, cause):
        if isinstance(exc, urllib.error.HTTPError):
            code = int(exc.code)
            return code in (408, 429) or (500 <= code < 600)
    for exc in (error, cause):
        if isinstance(exc, (TimeoutError, OSError, urllib.error.URLError, http.client.HTTPException)):
            return True
    msg = str(error)
    http_match = _HTTP_STATUS_RE.search(msg)
    if http_match is not None:
        code = int(http_match.group(1))
        return code in (408, 429) or (500 <= code < 600)
    low = msg.lower()
    return any(token in low for token in (
        "timed out",
        "timeout",
        "network error",
        "uniprot id mapping job failed",
        "uniprot id mapping did not return a jobid",
        "server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "too many requests",
        "incompleteread",
        "connection reset",
        "remote end closed",
    ))


def uniprot_chunk_size(from_db: str) -> int:
    """Return a responsive chunk size for UniProt ID mapping from ``from_db``."""
    return UNIPROT_IDMAP_CHUNK_SIZE if from_db == NS_UNIPROT else UNIPROT_EXTERNAL_CHUNK_SIZE


def select_uniparc_uniprot_accessions(
    accessions: Sequence[str],
    *,
    limit: int | None = UNIPARC_MAX_ACCESSIONS_PER_ENTRY,
    cached_accessions: Collection[str] | None = None,
) -> list[str]:
    """Select up to ``limit`` prioritized UniProtKB accessions for one UniParc entry.

    Priority order (stable within each tier):
    1. Classic 6-character accessions (which cover almost all reviewed Swiss-Prot
       entries) ahead of 10-character ``A0A...`` TrEMBL accessions.
    2. Accessions already warm in the local cache / current session ahead of
       uncached ones so repeat fetches reuse cached entries without extra
       network calls.
    3. Original UniParc ordering.
    """
    unique = list(dict.fromkeys(str(ac).strip() for ac in accessions if str(ac).strip()))
    if not unique:
        return []
    if limit is not None and limit <= 0:
        return []
    cached_set = set(cached_accessions) if cached_accessions else set()
    ranked = [
        ac
        for _idx, ac in sorted(
            enumerate(unique),
            key=lambda pair: (
                0 if len(pair[1].split("-", 1)[0]) == 6 else 1,
                0 if pair[1] in cached_set else 1,
                pair[0],
            ),
        )
    ]
    return ranked if limit is None else ranked[:limit]

# Local SQLite cache defaults
CACHE_SCHEMA_VERSION = 1
DEFAULT_CACHE_TTL_SECONDS = 30 * 24 * 3600
DEFAULT_CACHE_MAX_BYTES = 200 * 1024 * 1024

UNIPROT_DIRECT_NAMESPACES = frozenset({
    NS_UNIPROT,
    NS_UNIPARC,
    NS_REFSEQ,
    NS_GENBANK,
    NS_PDB,
})
NCBI_FALLBACK_NAMESPACES = frozenset({NS_REFSEQ, NS_GENBANK})


def default_database_metadata_dir(cache_root: str | None = None) -> str:
    """Return the resolved directory for cached database metadata and BLASTp indexes.

    When ``cache_root`` is supplied explicitly, returns ``<cache_root>/Database_Metadata``.
    Otherwise resolves ``EMAPSSN_Config.DATABASE_METADATA_DIR`` (via
    ``EMAPSSN_Config.resolve_directory_path``) when ``EMAPSSN_Config`` is importable,
    falling back cleanly to ``Cache_Files/Database_Metadata`` when imported standalone.
    """
    if cache_root:
        return os.path.abspath(os.path.join(os.fspath(cache_root), "Database_Metadata"))
    try:
        import EMAPSSN_Config as cfg

        raw_dir = getattr(cfg, "DATABASE_METADATA_DIR", None)
        if raw_dir:
            resolve = getattr(cfg, "resolve_directory_path", None)
            resolved = resolve(raw_dir) if callable(resolve) else raw_dir
            if resolved and str(resolved).strip():
                return os.path.abspath(os.fspath(resolved))
        cfg_cache_root = (
            getattr(cfg, "CACHE_FILE_DIR", None)
            or getattr(cfg, "CACHE_DIR", None)
            or "Cache_Files"
        )
        return os.path.abspath(os.path.join(os.fspath(cfg_cache_root), "Database_Metadata"))
    except Exception:
        return os.path.abspath(os.path.join("Cache_Files", "Database_Metadata"))


def default_cache_db_path(cache_root: str | None = None) -> str:
    """Return the path to the local SQLite database-metadata cache."""
    return os.path.join(default_database_metadata_dir(cache_root=cache_root), "cache.sqlite3")


def default_blast_db_cache_dir(cache_root: str | None = None) -> str:
    """Return the directory where auto-indexed local BLASTp databases are cached."""
    return os.path.join(default_database_metadata_dir(cache_root=cache_root), "blast_dbs")


def _check_cancelled(job: Any) -> None:
    if job is not None and hasattr(job, "raise_if_cancelled"):
        job.raise_if_cancelled()


def _sleep_cancellable(seconds: float, job: Any) -> None:
    if seconds <= 0:
        _check_cancelled(job)
        return
    if job is not None and hasattr(job, "wait"):
        if job.wait(seconds):
            raise JobCancelled()
        _check_cancelled(job)
    else:
        time.sleep(seconds)


class _ScopedJob:
    """Wraps a parent ``JobHandle`` with an internal abort event for worker pools."""

    def __init__(self, parent_job: Any, abort_event: threading.Event):
        self._parent = parent_job
        self._abort = abort_event

    def raise_if_cancelled(self) -> None:
        if self._parent is not None and hasattr(self._parent, "raise_if_cancelled"):
            self._parent.raise_if_cancelled()
        if self._abort.is_set():
            raise JobCancelled()

    def wait(self, seconds: float) -> bool:
        if self._abort.is_set():
            return True
        if self._parent is not None and hasattr(self._parent, "wait"):
            deadline = time.monotonic() + float(seconds)
            while True:
                if self._abort.is_set():
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                if self._parent.wait(min(remaining, 0.05)):
                    return True
        return self._abort.wait(float(seconds))


def _chunked(items: Sequence[str], size: int) -> Iterable[list[str]]:
    step = max(1, int(size))
    for start in range(0, len(items), step):
        yield list(items[start : start + step])


def _parse_unquoted_tsv(tsv_text: str) -> list[dict[str, str]]:
    """Parse UniProt's raw tab-separated output without CSV quote-mangling.

    UniProt TSV cells are unquoted and frequently contain literal quotes or
    CRLF endings (e.g. ``5'-...`` / ``"quoted"`` protein names) that break
    ``csv.DictReader`` under default quoting.
    """
    lines = tsv_text.splitlines()
    if not lines:
        return []
    header = lines[0].split("\t")
    if not any(h.strip() for h in header):
        return []
    n_cols = len(header)
    rows: list[dict[str, str]] = []
    for line in lines[1:]:
        if not line:
            continue
        cells = line.split("\t")
        if len(cells) < n_cols:
            cells.extend([""] * (n_cols - len(cells)))
        rows.append({header[i]: cells[i] for i in range(n_cols)})
    return rows


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop urllib from automatically following 303 redirects on UniProt status checks."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class MetadataCache:
    """Bounded SQLite TTL cache for database metadata lookups.

    Degrades transparently to an in-memory dictionary if the cache folder is
    unwritable (for example on a read-only installation).
    """

    def __init__(
        self,
        db_path: str | None = None,
        *,
        ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
    ):
        self.db_path = os.path.abspath(db_path) if db_path else None
        self.ttl_seconds = float(ttl_seconds)
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._memory: dict[str, tuple[float, Any]] = {}
        self._sqlite_ready = False
        self._sqlite_failed = False
        if self.db_path and os.path.exists(self.db_path):
            self._init_sqlite()

    def _ensure_sqlite_for_read(self) -> bool:
        if not self.db_path or self._sqlite_failed:
            return False
        if not os.path.exists(self.db_path):
            self._sqlite_ready = False
            return False
        if not self._sqlite_ready:
            self._init_sqlite()
        return self._sqlite_ready

    def _ensure_sqlite_for_write(self) -> bool:
        if not self.db_path or self._sqlite_failed:
            return False
        if not self._sqlite_ready or not os.path.exists(self.db_path):
            self._init_sqlite()
        return self._sqlite_ready

    @staticmethod
    def _make_key(provider: str, namespace: str, query_id: str) -> str:
        return f"v{CACHE_SCHEMA_VERSION}|{provider}|{namespace}|{query_id}"

    @contextmanager
    def _session(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_sqlite(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            with self._session() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metadata_cache (
                        cache_key TEXT PRIMARY KEY,
                        provider TEXT NOT NULL,
                        namespace TEXT NOT NULL,
                        query_id TEXT NOT NULL,
                        schema_version INTEGER NOT NULL,
                        payload_json TEXT NOT NULL,
                        fetched_at REAL NOT NULL,
                        last_used REAL NOT NULL,
                        byte_size INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_metadata_cache_last_used "
                    "ON metadata_cache(last_used)"
                )
            self._sqlite_ready = True
            self._sqlite_failed = False
        except Exception as error:
            print(f"Warning: Database metadata SQLite cache unavailable ({error}); using memory cache.")
            self._sqlite_ready = False
            self._sqlite_failed = True

    def stats(self) -> dict[str, Any]:
        """Return cache statistics without creating a missing database file."""
        ttl_days = max(0, int(round(self.ttl_seconds / 86400.0)))
        path_str = self.db_path or ""
        with self._lock:
            if not self._ensure_sqlite_for_read():
                mem_bytes = sum(
                    len(json.dumps(val, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                    for _ts, val in self._memory.values()
                )
                return {
                    "entry_count": len(self._memory),
                    "size_bytes": int(mem_bytes),
                    "path": path_str,
                    "ttl_days": ttl_days,
                    "max_bytes": self.max_bytes,
                }
            entry_count = 0
            payload_bytes = 0
            try:
                with self._session() as conn:
                    row = conn.execute(
                        "SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM metadata_cache "
                        "WHERE schema_version = ?",
                        (CACHE_SCHEMA_VERSION,),
                    ).fetchone()
                    if row:
                        entry_count = int(row[0] or 0)
                        payload_bytes = int(row[1] or 0)
            except Exception as error:
                print(f"Warning: Database metadata cache stats read failed ({error}).")
                return {
                    "entry_count": 0,
                    "size_bytes": 0,
                    "path": path_str,
                    "ttl_days": ttl_days,
                    "max_bytes": self.max_bytes,
                }
            if entry_count <= 0:
                size_bytes = 0
            else:
                file_bytes = 0
                for candidate in (self.db_path, f"{self.db_path}-wal"):
                    if candidate and os.path.exists(candidate):
                        try:
                            file_bytes += os.path.getsize(candidate)
                        except OSError:
                            pass
                size_bytes = max(file_bytes, payload_bytes)
            return {
                "entry_count": entry_count,
                "size_bytes": int(size_bytes),
                "path": path_str,
                "ttl_days": ttl_days,
                "max_bytes": self.max_bytes,
            }

    def clear(self) -> int:
        """Delete all cached entries (and VACUUM SQLite cleanly); return deleted row count."""
        with self._lock:
            if not self._ensure_sqlite_for_read():
                deleted = len(self._memory)
                self._memory.clear()
                return deleted
            deleted = 0
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            try:
                tbl = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='metadata_cache'"
                ).fetchone()
                if tbl is not None:
                    with conn:
                        cur = conn.execute("DELETE FROM metadata_cache")
                        deleted = int(cur.rowcount or 0)
                    # VACUUM cannot execute inside an active transaction.
                    conn.isolation_level = None
                    conn.execute("VACUUM")
                    try:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    except sqlite3.OperationalError:
                        pass
            except Exception as error:
                print(f"Warning: Database metadata cache clear failed ({error}).")
            finally:
                conn.close()
            self._memory.clear()
            return deleted

    def get_many(
        self,
        provider: str,
        namespace: str,
        query_ids: Sequence[str],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return ``{query_id: cached_payload}`` for unexpired hits."""
        unique = list(dict.fromkeys(str(q) for q in query_ids if q))
        if not unique:
            return {}
        ts = time.time() if now is None else float(now)
        cutoff = ts - self.ttl_seconds

        found: dict[str, Any] = {}
        touched_keys: list[str] = []
        key_to_qid = {self._make_key(provider, namespace, qid): qid for qid in unique}
        all_keys = list(key_to_qid.keys())

        with self._lock:
            if not self._ensure_sqlite_for_read():
                for qid in unique:
                    entry = self._memory.get(self._make_key(provider, namespace, qid))
                    if entry is not None and entry[0] >= cutoff:
                        found[qid] = entry[1]
                return found
            try:
                with self._session() as conn:
                    for batch in _chunked(all_keys, 500):
                        placeholders = ",".join("?" for _ in batch)
                        rows = conn.execute(
                            f"SELECT cache_key, payload_json, fetched_at FROM metadata_cache "
                            f"WHERE cache_key IN ({placeholders}) AND schema_version = ?",
                            (*batch, CACHE_SCHEMA_VERSION),
                        ).fetchall()
                        for cache_key, payload_json, fetched_at in rows:
                            if float(fetched_at) < cutoff:
                                continue
                            qid = key_to_qid.get(cache_key)
                            if qid is None:
                                continue
                            try:
                                found[qid] = json.loads(payload_json)
                                touched_keys.append(cache_key)
                            except Exception:
                                continue
                    if touched_keys:
                        for batch in _chunked(touched_keys, 500):
                            placeholders = ",".join("?" for _ in batch)
                            conn.execute(
                                f"UPDATE metadata_cache SET last_used = ? WHERE cache_key IN ({placeholders})",
                                (ts, *batch),
                            )
            except Exception as error:
                print(f"Warning: Database metadata cache read failed ({error}).")
        return found

    def get_cached_ids(
        self,
        provider: str,
        namespace: str,
        query_ids: Sequence[str],
        *,
        non_empty_only: bool = False,
        now: float | None = None,
    ) -> set[str]:
        """Return the subset of ``query_ids`` currently unexpired in cache."""
        unique = list(dict.fromkeys(str(q) for q in query_ids if q))
        if not unique:
            return set()
        ts = time.time() if now is None else float(now)
        cutoff = ts - self.ttl_seconds

        key_to_qid = {self._make_key(provider, namespace, qid): qid for qid in unique}
        all_keys = list(key_to_qid.keys())
        found: set[str] = set()

        with self._lock:
            if not self._ensure_sqlite_for_read():
                for qid in unique:
                    entry = self._memory.get(self._make_key(provider, namespace, qid))
                    if entry is not None and entry[0] >= cutoff:
                        if not non_empty_only or bool(entry[1]):
                            found.add(qid)
                return found
            try:
                non_empty_clause = (
                    " AND payload_json != '[]' AND payload_json != 'null'"
                    if non_empty_only
                    else ""
                )
                with self._session() as conn:
                    for batch in _chunked(all_keys, 500):
                        placeholders = ",".join("?" for _ in batch)
                        rows = conn.execute(
                            f"SELECT cache_key FROM metadata_cache "
                            f"WHERE cache_key IN ({placeholders}) "
                            f"AND schema_version = ? AND fetched_at >= ?{non_empty_clause}",
                            (*batch, CACHE_SCHEMA_VERSION, cutoff),
                        ).fetchall()
                        for (cache_key,) in rows:
                            qid = key_to_qid.get(cache_key)
                            if qid is not None:
                                found.add(qid)
            except Exception:
                return set()
        return found

    def count_cached(
        self,
        provider_namespace_ids: Sequence[tuple[str, str, str]],
        *,
        now: float | None = None,
    ) -> int:
        """Count how many ``(provider, namespace, query_id)`` tuples are warm in cache."""
        unique = list(dict.fromkeys(provider_namespace_ids))
        if not unique:
            return 0
        ts = time.time() if now is None else float(now)
        cutoff = ts - self.ttl_seconds

        keys = [self._make_key(p, ns, q) for p, ns, q in unique]
        total = 0
        with self._lock:
            if not self._ensure_sqlite_for_read():
                return sum(
                    1 for p, ns, q in unique
                    if (entry := self._memory.get(self._make_key(p, ns, q))) is not None and entry[0] >= cutoff
                )
            try:
                with self._session() as conn:
                    for batch in _chunked(keys, 500):
                        placeholders = ",".join("?" for _ in batch)
                        row = conn.execute(
                            f"SELECT COUNT(*) FROM metadata_cache "
                            f"WHERE cache_key IN ({placeholders}) AND schema_version = ? AND fetched_at >= ?",
                            (*batch, CACHE_SCHEMA_VERSION, cutoff),
                        ).fetchone()
                        if row:
                            total += int(row[0])
            except Exception:
                return 0
        return total

    def put_many(
        self,
        provider: str,
        namespace: str,
        entries: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> None:
        """Persist ``{query_id: payload}`` entries and enforce TTL / LRU size bounds."""
        if not entries:
            return
        ts = time.time() if now is None else float(now)

        with self._lock:
            if not self._ensure_sqlite_for_write():
                for qid, payload in entries.items():
                    self._memory[self._make_key(provider, namespace, str(qid))] = (ts, payload)
                return

            rows = []
            for qid, payload in entries.items():
                qid_str = str(qid)
                encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                rows.append((
                    self._make_key(provider, namespace, qid_str),
                    provider,
                    namespace,
                    qid_str,
                    CACHE_SCHEMA_VERSION,
                    encoded,
                    ts,
                    ts,
                    len(encoded.encode("utf-8")),
                ))

            try:
                with self._session() as conn:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO metadata_cache (
                            cache_key, provider, namespace, query_id,
                            schema_version, payload_json, fetched_at, last_used, byte_size
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                    self._prune_locked(conn, ts)
            except Exception as error:
                print(f"Warning: Database metadata cache write failed ({error}).")

    def _prune_locked(self, conn: sqlite3.Connection, now: float) -> None:
        cutoff = now - self.ttl_seconds
        conn.execute(
            "DELETE FROM metadata_cache WHERE fetched_at < ? OR schema_version != ?",
            (cutoff, CACHE_SCHEMA_VERSION),
        )
        if self.max_bytes <= 0:
            return
        row = conn.execute("SELECT COALESCE(SUM(byte_size), 0) FROM metadata_cache").fetchone()
        total_bytes = int(row[0]) if row else 0
        if total_bytes <= self.max_bytes:
            return
        target = int(self.max_bytes * 0.85)
        excess = total_bytes - target
        evict_keys: list[str] = []
        freed = 0
        for cache_key, byte_size in conn.execute(
            "SELECT cache_key, byte_size FROM metadata_cache ORDER BY last_used ASC"
        ):
            evict_keys.append(cache_key)
            freed += int(byte_size)
            if freed >= excess:
                break
        for batch in _chunked(evict_keys, 500):
            placeholders = ",".join("?" for _ in batch)
            conn.execute(f"DELETE FROM metadata_cache WHERE cache_key IN ({placeholders})", batch)


class PoliteHttpClient:
    """Pure-stdlib HTTPS transport with gzip, rate limiting, backoff, and cancellation."""

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = DEFAULT_HTTP_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        opener: Callable[..., Any] | None = None,
        no_redirect_opener: Callable[..., Any] | None = None,
    ):
        self.user_agent = user_agent
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self._opener = opener
        self._no_redirect_opener = no_redirect_opener
        self._rate_lock = threading.Lock()
        self._last_request_by_bucket: dict[str, float] = {}

    def _throttle(self, bucket: str, min_interval_s: float, job: Any) -> None:
        if min_interval_s <= 0:
            return
        while True:
            _check_cancelled(job)
            with self._rate_lock:
                now = time.monotonic()
                prev = self._last_request_by_bucket.get(bucket, 0.0)
                wait = (prev + min_interval_s) - now
                if wait <= 0:
                    self._last_request_by_bucket[bucket] = now
                    return
            _sleep_cancellable(min(wait, 0.5), job)

    def _open(
        self,
        request: urllib.request.Request,
        *,
        follow_redirects: bool = True,
        timeout: float | None = None,
    ):
        effective_timeout = self.timeout if timeout is None else float(timeout)
        if follow_redirects:
            if self._opener is not None:
                return self._opener(request, timeout=effective_timeout)
            return urllib.request.urlopen(request, timeout=effective_timeout)
        if self._no_redirect_opener is not None:
            return self._no_redirect_opener(request, timeout=effective_timeout)
        if self._opener is not None:
            return self._opener(request, timeout=effective_timeout)
        opener = urllib.request.build_opener(_NoRedirectHandler)
        return opener.open(request, timeout=effective_timeout)

    @staticmethod
    def _read_decoded_bytes(response: Any) -> bytes:
        raw = response.read()
        headers = getattr(response, "headers", None)
        encoding = ""
        if headers is not None and hasattr(headers, "get"):
            encoding = str(headers.get("Content-Encoding") or "").lower()
        # Unwrap up to 3 gzip layers: UniProt's CDN edge occasionally double-gzips
        # responses (e.g. /uniparc/search) when Accept-Encoding: gzip is sent.
        for layer in range(3):
            if raw[:2] == b"\x1f\x8b" or (layer == 0 and "gzip" in encoding):
                try:
                    raw = gzip.decompress(raw)
                except OSError:
                    break
            else:
                break
        return raw

    def request_bytes(
        self,
        url: str,
        *,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        follow_redirects: bool = True,
        rate_bucket: str = "default",
        min_interval_s: float = 0.0,
        timeout: float | None = None,
        job: Any = None,
    ) -> tuple[int, dict[str, str], bytes]:
        """Execute an HTTP GET/POST with retries on transient errors and 429."""
        req_headers = {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip",
        }
        if headers:
            req_headers.update(headers)

        attempt = 0
        while True:
            _check_cancelled(job)
            self._throttle(rate_bucket, min_interval_s, job)
            request = urllib.request.Request(url, data=data, headers=req_headers)
            try:
                with self._open(request, follow_redirects=follow_redirects, timeout=timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    resp_headers = dict(resp.headers.items()) if getattr(resp, "headers", None) is not None else {}
                    body = self._read_decoded_bytes(resp)
                    return status, resp_headers, body
            except urllib.error.HTTPError as err:
                status = int(err.code)
                err_headers = dict(err.headers.items()) if err.headers is not None else {}
                # When follow_redirects=False, 3xx is an expected control response (e.g. UniProt 303).
                if not follow_redirects and status in (301, 302, 303, 307, 308):
                    try:
                        err.read()
                    except Exception:
                        pass
                    return status, err_headers, b""
                if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = None
                    for k, v in err_headers.items():
                        if k.lower() == "retry-after":
                            try:
                                retry_after = float(v)
                            except ValueError:
                                retry_after = None
                            break
                    delay = retry_after if retry_after is not None else (
                        min(30.0, (1.5 * (2 ** attempt)) + random.uniform(0.0, 0.5))
                    )
                    attempt += 1
                    _sleep_cancellable(delay, job)
                    continue
                detail = ""
                try:
                    detail = err.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"HTTP {status} from {urllib.parse.urlsplit(url).netloc}: {detail or err.reason}") from err
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as err:
                if attempt < self.max_retries:
                    delay = min(20.0, (1.2 * (2 ** attempt)) + random.uniform(0.0, 0.4))
                    attempt += 1
                    _sleep_cancellable(delay, job)
                    continue
                raise RuntimeError(f"Network error contacting {urllib.parse.urlsplit(url).netloc}: {err}") from err


class UniProtIdMappingProvider:
    """UniProtKB & UniRef batch mapper using ``rest.uniprot.org/idmapping``."""

    def __init__(self, http: PoliteHttpClient, *, base_url: str = UNIPROT_API_BASE):
        self.http = http
        self.base_url = base_url.rstrip("/")

    def _run_mapping_job(
        self,
        from_db: str,
        to_db: str,
        ids: Sequence[str],
        *,
        fields: Sequence[str],
        job: Any = None,
        poll_timeout_s: float = DEFAULT_POLL_TIMEOUT_S,
        on_phase: Callable[[str, float], None] | None = None,
    ) -> list[dict[str, str]]:
        started = time.monotonic()
        if on_phase is not None:
            on_phase("submit", 0.0)
        form_data = urllib.parse.urlencode({
            "from": from_db,
            "to": to_db,
            "ids": ",".join(ids),
        }).encode("utf-8")
        _status, _hdrs, run_body = self.http.request_bytes(
            f"{self.base_url}/idmapping/run",
            data=form_data,
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            rate_bucket="uniprot",
            min_interval_s=0.15,
            job=job,
        )
        run_json = json.loads(run_body.decode("utf-8"))
        job_id = run_json.get("jobId")
        if not job_id:
            raise RuntimeError(f"UniProt ID mapping did not return a jobId: {run_json}")

        # Poll status without auto-following 303 so we can rewrite /results/ -> /results/stream/.
        deadline = time.monotonic() + poll_timeout_s
        poll_interval = 0.5
        results_location: str | None = None
        while True:
            _check_cancelled(job)
            status, hdrs, body = self.http.request_bytes(
                f"{self.base_url}/idmapping/status/{job_id}",
                headers={"Accept": "application/json"},
                follow_redirects=False,
                rate_bucket="uniprot",
                min_interval_s=0.15,
                job=job,
            )
            if status in (301, 302, 303, 307, 308):
                for key, value in hdrs.items():
                    if key.lower() == "location":
                        results_location = value
                        break
                if results_location:
                    break
            elif status == 200 and body:
                payload = json.loads(body.decode("utf-8"))
                job_status = str(payload.get("jobStatus") or "").upper()
                if job_status in ("ERROR", "FAILED"):
                    messages = payload.get("messages") or payload.get("errors") or payload
                    raise RuntimeError(f"UniProt ID mapping job failed: {messages}")
                if "results" in payload or "failedIds" in payload or job_status == "FINISHED":
                    if to_db == "UniProtKB":
                        results_location = f"{self.base_url}/idmapping/uniprotkb/results/{job_id}"
                    elif to_db.startswith("UniRef"):
                        results_location = f"{self.base_url}/idmapping/uniref/results/{job_id}"
                    else:
                        results_location = f"{self.base_url}/idmapping/results/{job_id}"
                    break
            if time.monotonic() >= deadline:
                raise RuntimeError("UniProt ID mapping timed out while waiting for results.")
            if on_phase is not None:
                on_phase("poll", time.monotonic() - started)
            _sleep_cancellable(poll_interval, job)
            poll_interval = min(3.0, poll_interval * 1.4)

        if on_phase is not None:
            on_phase("download", time.monotonic() - started)
        if "/results/stream/" not in results_location and "/results/" in results_location:
            stream_base = results_location.replace("/results/", "/results/stream/", 1)
        else:
            stream_base = results_location
        sep = "&" if "?" in stream_base else "?"
        query = urllib.parse.urlencode({"format": "tsv", "fields": ",".join(fields)})
        stream_url = f"{stream_base}{sep}{query}"

        _st, _sh, tsv_bytes = self.http.request_bytes(
            stream_url,
            headers={"Accept": "text/tab-separated-values"},
            rate_bucket="uniprot",
            min_interval_s=0.1,
            timeout=DEFAULT_STREAM_HTTP_TIMEOUT_S,
            job=job,
        )
        tsv_text = tsv_bytes.decode("utf-8", errors="replace")
        return _parse_unquoted_tsv(tsv_text)

    def map_to_uniprotkb(
        self,
        from_db: str,
        query_ids: Sequence[str],
        *,
        fields: Sequence[str] = UNIPROT_ALL_FIELDS,
        chunk_size: int | None = None,
        min_split_size: int | None = None,
        max_workers: int = DEFAULT_UNIPROT_MAX_WORKERS,
        display_label: str | None = None,
        unit_label: str = "IDs",
        job: Any = None,
        on_chunk: Callable[[int, int], None] | None = None,
        on_chunk_result: Callable[[dict[str, list[dict[str, str]]], int, int], None] | None = None,
        on_chunk_error: Callable[[list[str], Exception], None] | None = None,
        on_status: Callable[[float, int, str], None] | None = None,
    ) -> dict[str, list[dict[str, str]]]:
        """Map ``query_ids`` from ``from_db`` to UniProtKB rows grouped by ``From``."""
        unique = list(dict.fromkeys(str(q) for q in query_ids if q))
        grouped: dict[str, list[dict[str, str]]] = {q: [] for q in unique}
        if not unique:
            return grouped
        label = display_label or f"UniProtKB ({from_db})"
        unit = unit_label or "IDs"
        canon_map = {q.upper(): q for q in unique}
        step = chunk_size if chunk_size is not None else uniprot_chunk_size(from_db)
        effective_min_split = max(
            1,
            int(UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE if min_split_size is None else min_split_size),
        )
        chunks = list(_chunked(unique, step))
        total_chunks = len(chunks)
        total = len(unique)
        workers = min(max(1, int(max_workers)), total_chunks)

        state_lock = threading.Lock()
        done = 0
        in_flight_frac: dict[int, float] = {}

        def _execute_chunk(chunk_idx: int, chunk: list[str], chunk_job: Any) -> None:
            base_label = f"chunk {chunk_idx}/{total_chunks}" if total_chunks > 1 else f"{len(chunk):,} {unit}"

            def _run_slice(slice_ids: list[str], slice_label: str) -> None:
                nonlocal done
                _check_cancelled(chunk_job)
                slice_len = len(slice_ids)

                def _phase(phase: str, elapsed: float) -> None:
                    if on_status is None:
                        return
                    if phase == "submit":
                        sub = 0.05
                    elif phase == "poll":
                        # Smooth asymptotic creep from 8% to 82% of the current slice while waiting on UniProt.
                        sub = 0.08 + 0.74 * (1.0 - math.exp(-max(0.0, elapsed) / 20.0))
                    else:
                        sub = 0.90
                    with state_lock:
                        in_flight_frac[chunk_idx] = sub * slice_len
                        cur_done = done
                        est_done = min(float(total), float(done) + sum(in_flight_frac.values()))
                    if phase == "submit":
                        msg = f"{label} — submitting {slice_label} ({cur_done:,}/{total:,} {unit})..."
                    elif phase == "poll":
                        msg = f"Waiting on {label} — {slice_label} ({int(elapsed)}s elapsed, {cur_done:,}/{total:,} {unit})..."
                    else:
                        msg = f"Downloading {label} — {slice_label}..."
                    on_status(est_done, total, msg)

                try:
                    rows = self._run_mapping_job(
                        from_db, "UniProtKB", slice_ids, fields=fields, job=chunk_job, on_phase=_phase
                    )
                except JobCancelled:
                    with state_lock:
                        in_flight_frac.pop(chunk_idx, None)
                    raise
                except Exception as error:
                    with state_lock:
                        in_flight_frac.pop(chunk_idx, None)
                    _check_cancelled(chunk_job)
                    if _is_splittable_uniprot_error(error) and slice_len > effective_min_split:
                        mid = slice_len // 2
                        left = slice_ids[:mid]
                        right = slice_ids[mid:]
                        if on_status is not None:
                            with state_lock:
                                est_done = min(float(total), float(done) + sum(in_flight_frac.values()))
                            on_status(
                                est_done,
                                total,
                                f"{label} — retrying {slice_label} in smaller batches ({len(left):,} + {len(right):,} {unit})...",
                            )
                        _run_slice(left, f"{slice_label} (1/2)")
                        _run_slice(right, f"{slice_label} (2/2)")
                        return
                    if on_chunk_error is None:
                        raise
                    with state_lock:
                        done += slice_len
                        cur_done = done
                    on_chunk_error(list(slice_ids), error)
                    if on_chunk is not None:
                        on_chunk(cur_done, total)
                    return

                chunk_grouped: dict[str, list[dict[str, str]]] = {q: [] for q in slice_ids}
                for row in rows:
                    src = str(row.get("From") or row.get("Entry") or "").strip()
                    key = src if src in chunk_grouped else canon_map.get(src.upper())
                    if key is not None and key in chunk_grouped:
                        chunk_grouped[key].append(row)
                with state_lock:
                    in_flight_frac.pop(chunk_idx, None)
                    for key, item_rows in chunk_grouped.items():
                        if item_rows:
                            grouped[key].extend(item_rows)
                    done += slice_len
                    cur_done = done
                if on_chunk_result is not None:
                    on_chunk_result(chunk_grouped, cur_done, total)
                if on_chunk is not None:
                    on_chunk(cur_done, total)

            _run_slice(chunk, base_label)

        if total_chunks <= 1 or workers <= 1:
            for chunk_idx, chunk in enumerate(chunks, 1):
                _execute_chunk(chunk_idx, chunk, job)
            return grouped

        abort_event = threading.Event()
        scoped_job = _ScopedJob(job, abort_event)
        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="uniprot-kb")
        try:
            pending_iter = iter(enumerate(chunks, 1))
            active: set[Any] = set()
            exhausted = False
            while True:
                while not exhausted and len(active) < workers:
                    _check_cancelled(scoped_job)
                    try:
                        c_idx, c_items = next(pending_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    active.add(executor.submit(_execute_chunk, c_idx, c_items, scoped_job))
                if not active:
                    break
                finished, active = wait_futures(active, return_when=FIRST_COMPLETED)
                for fut in finished:
                    fut.result()
        except BaseException:
            abort_event.set()
            raise
        finally:
            abort_event.set()
            executor.shutdown(wait=True, cancel_futures=True)
        return grouped

    def map_uniprot_to_uniref(
        self,
        accessions: Sequence[str],
        *,
        level: str = "UniRef90",
        chunk_size: int | None = None,
        min_split_size: int | None = None,
        max_workers: int = DEFAULT_UNIPROT_MAX_WORKERS,
        job: Any = None,
        on_chunk: Callable[[int, int], None] | None = None,
        on_chunk_result: Callable[[dict[str, str], int, int], None] | None = None,
        on_chunk_error: Callable[[list[str], Exception], None] | None = None,
        on_status: Callable[[float, int, str], None] | None = None,
    ) -> dict[str, str]:
        """Map UniProtKB accessions to ``UniRef90`` or ``UniRef50`` cluster IDs."""
        unique = list(dict.fromkeys(str(a) for a in accessions if a))
        result: dict[str, str] = {a: "" for a in unique}
        if not unique:
            return result
        canon_map = {a.upper(): a for a in unique}
        step = chunk_size if chunk_size is not None else UNIPROT_IDMAP_CHUNK_SIZE
        effective_min_split = max(
            1,
            int(UNIPROT_MIN_ADAPTIVE_CHUNK_SIZE if min_split_size is None else min_split_size),
        )
        chunks = list(_chunked(unique, step))
        total_chunks = len(chunks)
        total = len(unique)
        workers = min(max(1, int(max_workers)), total_chunks)

        state_lock = threading.Lock()
        done = 0
        in_flight_frac: dict[int, float] = {}

        def _execute_chunk(chunk_idx: int, chunk: list[str], chunk_job: Any) -> None:
            base_label = f"chunk {chunk_idx}/{total_chunks}" if total_chunks > 1 else f"{len(chunk):,} IDs"

            def _run_slice(slice_ids: list[str], slice_label: str) -> None:
                nonlocal done
                _check_cancelled(chunk_job)
                slice_len = len(slice_ids)

                def _phase(phase: str, elapsed: float) -> None:
                    if on_status is None:
                        return
                    if phase == "submit":
                        sub = 0.05
                    elif phase == "poll":
                        sub = 0.08 + 0.74 * (1.0 - math.exp(-max(0.0, elapsed) / 15.0))
                    else:
                        sub = 0.90
                    with state_lock:
                        in_flight_frac[chunk_idx] = sub * slice_len
                        cur_done = done
                        est_done = min(float(total), float(done) + sum(in_flight_frac.values()))
                    if phase == "submit":
                        msg = f"{level} clusters — submitting {slice_label} ({cur_done:,}/{total:,})..."
                    elif phase == "poll":
                        msg = f"Waiting on {level} clusters — {slice_label} ({int(elapsed)}s elapsed, {cur_done:,}/{total:,})..."
                    else:
                        msg = f"Downloading {level} clusters — {slice_label}..."
                    on_status(est_done, total, msg)

                try:
                    rows = self._run_mapping_job(
                        NS_UNIPROT, level, slice_ids, fields=("id",), job=chunk_job, on_phase=_phase
                    )
                except JobCancelled:
                    with state_lock:
                        in_flight_frac.pop(chunk_idx, None)
                    raise
                except Exception as error:
                    with state_lock:
                        in_flight_frac.pop(chunk_idx, None)
                    _check_cancelled(chunk_job)
                    if _is_splittable_uniprot_error(error) and slice_len > effective_min_split:
                        mid = slice_len // 2
                        left = slice_ids[:mid]
                        right = slice_ids[mid:]
                        if on_status is not None:
                            with state_lock:
                                est_done = min(float(total), float(done) + sum(in_flight_frac.values()))
                            on_status(
                                est_done,
                                total,
                                f"{level} clusters — retrying {slice_label} in smaller batches ({len(left):,} + {len(right):,} IDs)...",
                            )
                        _run_slice(left, f"{slice_label} (1/2)")
                        _run_slice(right, f"{slice_label} (2/2)")
                        return
                    if on_chunk_error is None:
                        raise
                    with state_lock:
                        done += slice_len
                        cur_done = done
                    on_chunk_error(list(slice_ids), error)
                    if on_chunk is not None:
                        on_chunk(cur_done, total)
                    return

                chunk_out: dict[str, str] = {a: "" for a in slice_ids}
                for row in rows:
                    src = str(row.get("From") or "").strip()
                    cluster_id = str(row.get("Cluster ID") or row.get("id") or "").strip()
                    key = src if src in chunk_out else canon_map.get(src.upper())
                    if key is not None and key in chunk_out and cluster_id and not chunk_out[key]:
                        chunk_out[key] = cluster_id
                with state_lock:
                    in_flight_frac.pop(chunk_idx, None)
                    for key, cluster_id in chunk_out.items():
                        if cluster_id and not result[key]:
                            result[key] = cluster_id
                    done += slice_len
                    cur_done = done
                if on_chunk_result is not None:
                    on_chunk_result(chunk_out, cur_done, total)
                if on_chunk is not None:
                    on_chunk(cur_done, total)

            _run_slice(chunk, base_label)

        if total_chunks <= 1 or workers <= 1:
            for chunk_idx, chunk in enumerate(chunks, 1):
                _execute_chunk(chunk_idx, chunk, job)
            return result

        abort_event = threading.Event()
        scoped_job = _ScopedJob(job, abort_event)
        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="uniprot-ref")
        try:
            pending_iter = iter(enumerate(chunks, 1))
            active: set[Any] = set()
            exhausted = False
            while True:
                while not exhausted and len(active) < workers:
                    _check_cancelled(scoped_job)
                    try:
                        c_idx, c_items = next(pending_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    active.add(executor.submit(_execute_chunk, c_idx, c_items, scoped_job))
                if not active:
                    break
                finished, active = wait_futures(active, return_when=FIRST_COMPLETED)
                for fut in finished:
                    fut.result()
        except BaseException:
            abort_event.set()
            raise
        finally:
            abort_event.set()
            executor.shutdown(wait=True, cancel_futures=True)
        return result


class UniParcChecksumProvider:
    """Header-agnostic exact sequence MD5 lookup via ``rest.uniprot.org/uniparc/search``."""

    def __init__(self, http: PoliteHttpClient, *, base_url: str = UNIPROT_API_BASE):
        self.http = http
        self.base_url = base_url.rstrip("/")

    def lookup_md5s(
        self,
        md5_list: Sequence[str],
        *,
        job: Any = None,
        on_batch: Callable[[int, int], None] | None = None,
        on_batch_result: Callable[[dict[str, dict[str, Any] | None], int, int], None] | None = None,
        on_batch_error: Callable[[list[str], Exception], None] | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        """Resolve uppercase 32-char MD5 checksums to compact UniParc records."""
        unique = list(dict.fromkeys(str(m).strip().upper() for m in md5_list if m))
        results: dict[str, dict[str, Any] | None] = {m: None for m in unique}
        done = 0
        total = len(unique)

        for batch in _chunked(unique, UNIPARC_MD5_BATCH_SIZE):
            _check_cancelled(job)
            try:
                query_expr = " OR ".join(f"checksum:{m}" for m in batch)
                params = urllib.parse.urlencode({
                    "query": query_expr,
                    "format": "json",
                    "size": str(max(50, len(batch) * 2)),
                })
                url = f"{self.base_url}/uniparc/search?{params}"
                _status, _hdrs, body = self.http.request_bytes(
                    url,
                    headers={"Accept": "application/json"},
                    rate_bucket="uniprot",
                    min_interval_s=0.15,
                    job=job,
                )
                payload = json.loads(body.decode("utf-8"))
                batch_out: dict[str, dict[str, Any] | None] = {m: None for m in batch}
                for item in payload.get("results") or ():
                    seq_obj = item.get("sequence") or {}
                    md5_val = str(seq_obj.get("md5") or "").strip().upper()
                    if not md5_val or md5_val not in batch_out:
                        continue
                    entry = {
                        "uniParcId": str(item.get("uniParcId") or "").strip(),
                        "uniProtKBAccessions": [
                            str(ac).strip()
                            for ac in (item.get("uniProtKBAccessions") or ())
                            if str(ac).strip()
                        ],
                        "commonTaxons": item.get("commonTaxons") or [],
                        "sequence": {
                            "length": seq_obj.get("length"),
                            "md5": md5_val,
                        },
                    }
                    batch_out[md5_val] = entry
                    results[md5_val] = entry
            except JobCancelled:
                raise
            except Exception as error:
                _check_cancelled(job)
                if on_batch_error is None:
                    raise
                done += len(batch)
                on_batch_error(list(batch), error)
                if on_batch is not None:
                    on_batch(done, total)
                continue
            done += len(batch)
            if on_batch_result is not None:
                on_batch_result(batch_out, done, total)
            if on_batch is not None:
                on_batch(done, total)

        return results


class NcbiProteinProvider:
    """NCBI E-utilities fallback for RefSeq/GenBank protein accessions & taxonomy."""

    def __init__(
        self,
        http: PoliteHttpClient,
        *,
        base_url: str = NCBI_EUTILS_BASE,
        api_key: str | None = None,
    ):
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or os.environ.get("NCBI_API_KEY") or "").strip() or None

    @property
    def _min_interval(self) -> float:
        # NCBI policy: max 3 req/s without key, 10 req/s with API key.
        return 0.12 if self.api_key else 0.36

    def _base_params(self) -> dict[str, str]:
        params = {
            "tool": NCBI_TOOL_NAME,
            "email": NCBI_CONTACT_EMAIL,
        }
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def lookup_proteins(
        self,
        accessions: Sequence[str],
        *,
        job: Any = None,
        on_batch: Callable[[int, int], None] | None = None,
        on_batch_result: Callable[[dict[str, dict[str, Any] | None], int, int], None] | None = None,
        on_batch_error: Callable[[list[str], Exception], None] | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        """Fetch protein summaries via ``esummary.fcgi`` for RefSeq/GenBank IDs."""
        unique = list(dict.fromkeys(str(a).strip() for a in accessions if a))
        out: dict[str, dict[str, Any] | None] = {a: None for a in unique}
        # Match by full accession.version AND versionless caption.
        upper_to_orig: dict[str, list[str]] = {}
        for orig in unique:
            u = orig.upper()
            upper_to_orig.setdefault(u, []).append(orig)
            base = u.split(".", 1)[0]
            if base != u:
                upper_to_orig.setdefault(base, []).append(orig)

        done = 0
        total = len(unique)
        for batch in _chunked(unique, NCBI_ESUMMARY_BATCH_SIZE):
            _check_cancelled(job)
            try:
                params = {
                    **self._base_params(),
                    "db": "protein",
                    "retmode": "json",
                    "id": ",".join(batch),
                }
                data = urllib.parse.urlencode(params).encode("utf-8")
                _status, _hdrs, body = self.http.request_bytes(
                    f"{self.base_url}/esummary.fcgi",
                    data=data,
                    headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                    rate_bucket="ncbi",
                    min_interval_s=self._min_interval,
                    job=job,
                )
                payload = json.loads(body.decode("utf-8"))
                result_map = payload.get("result") or {}
                uids = result_map.get("uids") or []
                batch_out: dict[str, dict[str, Any] | None] = {a: None for a in batch}
                for uid in uids:
                    entry = result_map.get(str(uid))
                    if not isinstance(entry, Mapping):
                        continue
                    compact = {
                        "caption": str(entry.get("caption") or "").strip(),
                        "accessionversion": str(entry.get("accessionversion") or "").strip(),
                        "title": str(entry.get("title") or "").strip(),
                        "organism": str(entry.get("organism") or "").strip(),
                        "taxid": entry.get("taxid"),
                        "slen": entry.get("slen"),
                    }
                    acc_ver = compact["accessionversion"].upper()
                    cap = compact["caption"].upper()
                    targets = upper_to_orig.get(acc_ver) or upper_to_orig.get(cap) or []
                    for orig in targets:
                        if out.get(orig) is None:
                            out[orig] = compact
                        if orig in batch_out and batch_out[orig] is None:
                            batch_out[orig] = compact
            except JobCancelled:
                raise
            except Exception as error:
                _check_cancelled(job)
                if on_batch_error is None:
                    raise
                done += len(batch)
                on_batch_error(list(batch), error)
                if on_batch is not None:
                    on_batch(done, total)
                continue
            done += len(batch)
            if on_batch_result is not None:
                on_batch_result(batch_out, done, total)
            if on_batch is not None:
                on_batch(done, total)

        return out

    def lookup_taxonomy(
        self,
        taxids: Sequence[str],
        *,
        job: Any = None,
        on_batch: Callable[[int, int], None] | None = None,
        on_batch_result: Callable[[dict[str, list[tuple[str, str]]], int, int], None] | None = None,
        on_batch_error: Callable[[list[str], Exception], None] | None = None,
    ) -> dict[str, list[tuple[str, str]]]:
        """Fetch taxonomic rank lineages via ``efetch.fcgi?db=taxonomy&retmode=xml``."""
        unique = list(dict.fromkeys(
            str(t).strip() for t in taxids if str(t or "").strip().isdigit() and int(str(t).strip()) > 0
        ))
        lineages: dict[str, list[tuple[str, str]]] = {t: [] for t in unique}
        done = 0
        total = len(unique)
        for batch in _chunked(unique, NCBI_TAXONOMY_BATCH_SIZE):
            _check_cancelled(job)
            try:
                params = {
                    **self._base_params(),
                    "db": "taxonomy",
                    "retmode": "xml",
                    "id": ",".join(batch),
                }
                data = urllib.parse.urlencode(params).encode("utf-8")
                _status, _hdrs, body = self.http.request_bytes(
                    f"{self.base_url}/efetch.fcgi",
                    data=data,
                    headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/xml"},
                    rate_bucket="ncbi",
                    min_interval_s=self._min_interval,
                    job=job,
                )
            except JobCancelled:
                raise
            except Exception as error:
                _check_cancelled(job)
                if on_batch_error is None:
                    raise
                done += len(batch)
                on_batch_error(list(batch), error)
                if on_batch is not None:
                    on_batch(done, total)
                continue
            batch_out: dict[str, list[tuple[str, str]]] = {t: [] for t in batch}
            try:
                root = ET.fromstring(body.decode("utf-8", errors="replace"))
            except ET.ParseError as error:
                done += len(batch)
                if on_batch_error is not None:
                    on_batch_error(list(batch), RuntimeError(f"Malformed NCBI taxonomy XML response: {error}"))
                if on_batch is not None:
                    on_batch(done, total)
                continue
            for taxon in root.findall("Taxon"):
                tid = (taxon.findtext("TaxId") or "").strip()
                if not tid:
                    continue
                pairs: list[tuple[str, str]] = []
                for node in taxon.findall("./LineageEx/Taxon"):
                    rank = (node.findtext("Rank") or "").strip()
                    sci = (node.findtext("ScientificName") or "").strip()
                    if rank and sci:
                        pairs.append((rank, sci))
                own_rank = (taxon.findtext("Rank") or "").strip()
                own_name = (taxon.findtext("ScientificName") or "").strip()
                if own_rank and own_name:
                    pairs.append((own_rank, own_name))
                lineages[tid] = pairs
                if tid in batch_out:
                    batch_out[tid] = pairs
            done += len(batch)
            if on_batch_result is not None:
                on_batch_result(batch_out, done, total)
            if on_batch is not None:
                on_batch(done, total)
        return lineages

    def lookup_genpept_xml(
        self,
        accessions: Sequence[str],
        *,
        job: Any = None,
        on_batch: Callable[[int, int], None] | None = None,
        on_batch_result: Callable[[dict[str, dict[str, Any] | None], int, int], None] | None = None,
        on_batch_error: Callable[[list[str], Exception], None] | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        """Fetch GenPept ``GBSeq`` XML via ``efetch.fcgi?db=protein&retmode=xml``."""
        unique = list(dict.fromkeys(str(a).strip() for a in accessions if a))
        out: dict[str, dict[str, Any] | None] = {a: None for a in unique}
        if not unique:
            return out

        upper_to_orig: dict[str, list[str]] = {}
        for orig in unique:
            u = orig.upper()
            upper_to_orig.setdefault(u, []).append(orig)
            base = u.split(".", 1)[0]
            if base != u:
                upper_to_orig.setdefault(base, []).append(orig)

        done = 0
        total = len(unique)
        for batch in _chunked(unique, NCBI_EFETCH_BATCH_SIZE):
            _check_cancelled(job)
            try:
                params = {
                    **self._base_params(),
                    "db": "protein",
                    "retmode": "xml",
                    "id": ",".join(batch),
                }
                data = urllib.parse.urlencode(params).encode("utf-8")
                _status, _hdrs, body = self.http.request_bytes(
                    f"{self.base_url}/efetch.fcgi",
                    data=data,
                    headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/xml"},
                    rate_bucket="ncbi",
                    min_interval_s=self._min_interval,
                    job=job,
                )
                parsed_by_key = parse_gbseq_xml(body)
                batch_out: dict[str, dict[str, Any] | None] = {a: None for a in batch}
                for acc_key, entry in parsed_by_key.items():
                    targets = upper_to_orig.get(acc_key) or upper_to_orig.get(acc_key.split(".", 1)[0]) or []
                    for orig in targets:
                        if out.get(orig) is None:
                            out[orig] = entry
                        if orig in batch_out and batch_out[orig] is None:
                            batch_out[orig] = entry
            except JobCancelled:
                raise
            except Exception as error:
                _check_cancelled(job)
                if on_batch_error is None:
                    raise
                done += len(batch)
                on_batch_error(list(batch), error)
                if on_batch is not None:
                    on_batch(done, total)
                continue
            done += len(batch)
            if on_batch_result is not None:
                on_batch_result(batch_out, done, total)
            if on_batch is not None:
                on_batch(done, total)
        return out


def _parse_gb_feature_interval(feature_elem: ET.Element) -> tuple[int | None, int | None]:
    """Extract ``(start, end)`` residue coordinates from one ``<GBFeature>`` element."""
    starts: list[int] = []
    ends: list[int] = []
    for interval in feature_elem.findall("./GBFeature_intervals/GBInterval"):
        from_txt = (interval.findtext("GBInterval_from") or "").strip()
        to_txt = (interval.findtext("GBInterval_to") or "").strip()
        pt_txt = (interval.findtext("GBInterval_point") or "").strip()
        if from_txt.isdigit():
            starts.append(int(from_txt))
        if to_txt.isdigit():
            ends.append(int(to_txt))
        if pt_txt.isdigit():
            starts.append(int(pt_txt))
            ends.append(int(pt_txt))
    if starts or ends:
        start_val = min(starts) if starts else min(ends)
        end_val = max(ends) if ends else max(starts)
        return start_val, end_val
    loc_text = (feature_elem.findtext("GBFeature_location") or "").strip()
    if loc_text:
        nums = [int(tok) for tok in _INT_TOKEN_RE.findall(loc_text)]
        if nums:
            return nums[0], nums[-1]
    return None, None


def parse_gbseq_xml(xml_payload: bytes | str) -> dict[str, dict[str, Any]]:
    """Parse NCBI ``GBSet`` / ``GBSeq`` XML into compact per-accession annotation dicts.

    Returns ``{UPPER_ACCESSION: {"gene": str, "ec_numbers": list[str], "regions": list[dict]}}``.
    Raises ``RuntimeError`` on malformed XML so callers can warn without caching corrupt data.
    """
    text = xml_payload.decode("utf-8", errors="replace") if isinstance(xml_payload, (bytes, bytearray)) else str(xml_payload)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        raise RuntimeError(f"Malformed NCBI GenPept XML response: {error}") from error

    by_key: dict[str, dict[str, Any]] = {}
    for seq_elem in root.findall(".//GBSeq"):
        acc_keys: list[str] = []
        for tag in ("GBSeq_accession-version", "GBSeq_primary-accession", "GBSeq_locus"):
            val = (seq_elem.findtext(tag) or "").strip()
            if val:
                acc_keys.append(val.upper())
        for seqid_elem in seq_elem.findall("./GBSeq_other-seqids/GBSeqid"):
            raw_id = (seqid_elem.text or "").strip()
            if not raw_id:
                continue
            for token in raw_id.split("|"):
                tok = token.strip()
                if tok and any(ch.isdigit() for ch in tok):
                    acc_keys.append(tok.upper())

        if not acc_keys:
            continue

        gene_primary = ""
        locus_tag = ""
        ec_numbers: list[str] = []
        ec_seen: set[str] = set()
        regions: list[dict[str, Any]] = []
        region_seen: set[tuple[int | None, int | None, str]] = set()

        for feat in seq_elem.findall("./GBSeq_feature-table/GBFeature"):
            key = (feat.findtext("GBFeature_key") or "").strip().lower()
            quals: list[tuple[str, str]] = []
            for qual in feat.findall("./GBFeature_quals/GBQualifier"):
                qname = (qual.findtext("GBQualifier_name") or "").strip()
                qval = (qual.findtext("GBQualifier_value") or "").strip()
                if qname and qval:
                    quals.append((qname, qval))

            if key in ("cds", "gene"):
                for qname, qval in quals:
                    qlow = qname.lower()
                    if qlow == "gene" and not gene_primary:
                        gene_primary = qval
                    elif qlow == "locus_tag" and not locus_tag:
                        locus_tag = qval

            if key in ("protein", "cds"):
                for qname, qval in quals:
                    if qname.lower() == "ec_number" and qval not in ec_seen:
                        ec_seen.add(qval)
                        ec_numbers.append(qval)

            if key == "region":
                region_name = ""
                note = ""
                cdd_ids: list[str] = []
                for qname, qval in quals:
                    qlow = qname.lower()
                    if qlow == "region_name" and not region_name:
                        region_name = qval
                    elif qlow == "note" and not note:
                        note = qval
                    elif qlow == "db_xref" and qval.upper().startswith("CDD:"):
                        if qval not in cdd_ids:
                            cdd_ids.append(qval)
                start, end = _parse_gb_feature_interval(feat)
                display_name = (
                    region_name
                    or (note.split(";", 1)[0].strip() if note else "")
                    or (cdd_ids[0] if cdd_ids else "")
                )
                if display_name:
                    dedup_key = (start, end, display_name.lower())
                    if dedup_key not in region_seen:
                        region_seen.add(dedup_key)
                        regions.append({
                            "name": display_name,
                            "region_name": region_name,
                            "note": note,
                            "cdd_ids": cdd_ids,
                            "start": start,
                            "end": end,
                        })

        regions.sort(
            key=lambda item: (
                item["start"] if item["start"] is not None else 10**9,
                item["end"] if item["end"] is not None else 10**9,
            )
        )
        compact = {
            "gene": gene_primary or locus_tag,
            "ec_numbers": ec_numbers,
            "regions": regions,
        }
        for acc_key in dict.fromkeys(acc_keys):
            by_key.setdefault(acc_key, compact)
    return by_key


def resolve_local_blast_db_input(path_str: str | None) -> tuple[str, str]:
    """Validate an explicit opt-in local BLASTp reference DB prefix or FASTA path.

    Returns ``("", "")`` when blank, ``("blastdb", prefix)`` for an existing
    indexed protein BLAST DB, or ``("fasta", abs_path)`` for a local FASTA file.
    Raises ``ValueError`` when a non-empty path does not point to an existing DB or file.
    """
    raw = str(path_str or "").strip()
    if not raw:
        return "", ""
    expanded = os.path.abspath(os.path.expanduser(raw))
    lower = expanded.lower()
    for suffix in _BLAST_DB_INDEX_SUFFIXES:
        if lower.endswith(suffix) and os.path.isfile(expanded):
            return "blastdb", expanded[: -len(suffix)]
    if any(os.path.isfile(f"{expanded}{suffix}") for suffix in _BLAST_DB_CHECK_SUFFIXES):
        return "blastdb", expanded
    if os.path.isfile(expanded):
        return "fasta", expanded
    raise ValueError(f"Local BLASTp reference database or FASTA file not found: {raw!r}")


def _run_cancellable_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    job: Any = None,
) -> tuple[int, str, str]:
    """Run an external CLI tool without blocking cancellation."""
    _check_cancelled(job)
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(env),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        while True:
            _check_cancelled(job)
            try:
                stdout_bytes, stderr_bytes = proc.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
    except JobCancelled:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        raise
    stdout_text = stdout_bytes.decode("utf-8", errors="replace") if isinstance(stdout_bytes, (bytes, bytearray)) else str(stdout_bytes or "")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace") if isinstance(stderr_bytes, (bytes, bytearray)) else str(stderr_bytes or "")
    return int(proc.returncode or 0), stdout_text, stderr_text


def _ensure_local_blast_db(
    path_str: str,
    *,
    makeblastdb_exe: str,
    blast_cache_root: str,
    env: Mapping[str, str],
    job: Any = None,
) -> str:
    """Return a ready-to-query BLAST protein DB prefix, indexing a local FASTA if needed."""
    kind, resolved = resolve_local_blast_db_input(path_str)
    if kind == "blastdb":
        return resolved
    if kind != "fasta":
        raise ValueError(f"Local BLASTp reference database or FASTA file not found: {path_str!r}")

    stat = os.stat(resolved)
    digest = hashlib.sha256(
        f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:16]
    db_dir = os.path.join(blast_cache_root, digest)
    db_prefix = os.path.join(db_dir, "ref_db")
    if any(os.path.isfile(f"{db_prefix}{suffix}") for suffix in _BLAST_DB_CHECK_SUFFIXES):
        return db_prefix

    os.makedirs(db_dir, exist_ok=True)
    cmd = [
        makeblastdb_exe,
        "-in", resolved,
        "-dbtype", "prot",
        "-out", db_prefix,
    ]
    code, _out, err = _run_cancellable_subprocess(cmd, env=env, job=job)
    if code != 0:
        raise RuntimeError(f"makeblastdb failed (exit {code}): {err.strip() or 'unknown error'}")
    return db_prefix


def _run_local_blastp_rescue(
    unmatched_seqs: Sequence[tuple[int, str]],
    local_blast_db: str,
    *,
    blast_cache_root: str,
    min_identity: float = DEFAULT_BLAST_MIN_IDENTITY,
    max_evalue: float = DEFAULT_BLAST_MAX_EVALUE,
    blastp_dir: str | None = None,
    job: Any = None,
) -> dict[int, tuple[str, float]]:
    """Run local offline ``blastp`` on unmatched protein sequences.

    Returns ``{node_idx: (subject_accession, pident)}`` for hits passing
    ``pident >= min_identity`` and ``evalue <= max_evalue``.
    """
    if not unmatched_seqs:
        return {}
    folder = blastp_dir
    if folder is None:
        try:
            import EMAPSSN_Config as cfg
            folder = getattr(cfg, "BLASTP_DIR", "") or ""
        except Exception:
            folder = ""

    executables = find_executables(folder)
    env = blast_environment()
    db_prefix = _ensure_local_blast_db(
        local_blast_db,
        makeblastdb_exe=executables.makeblastdb,
        blast_cache_root=blast_cache_root,
        env=env,
        job=job,
    )

    tmp_dir = tempfile.mkdtemp(prefix="emapssn_blastp_")
    query_fasta = os.path.join(tmp_dir, "unmatched_queries.faa")
    try:
        with open(query_fasta, "w", encoding="utf-8", newline="\n") as handle:
            for node_idx, seq in unmatched_seqs:
                handle.write(f">node_{node_idx}\n{seq}\n")

        cmd = [
            executables.blastp,
            "-query", query_fasta,
            "-db", db_prefix,
            "-outfmt", "6 qseqid sacc pident evalue bitscore qcovs",
            "-max_target_seqs", "1",
            "-evalue", str(float(max_evalue)),
        ]
        code, stdout_text, stderr_text = _run_cancellable_subprocess(cmd, env=env, job=job)
        if code != 0:
            raise RuntimeError(f"blastp failed (exit {code}): {stderr_text.strip() or 'unknown error'}")
    finally:
        try:
            if os.path.exists(query_fasta):
                os.remove(query_fasta)
        except OSError:
            pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

    best_by_node: dict[int, tuple[str, float, float, float]] = {}
    min_id_val = float(min_identity)
    max_ev_val = float(max_evalue)
    for line in stdout_text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        qseqid = parts[0].strip()
        if not qseqid.startswith("node_"):
            continue
        try:
            node_idx = int(qseqid[5:])
            sacc = parts[1].strip()
            pident = float(parts[2])
            evalue = float(parts[3])
            bitscore = float(parts[4])
        except (TypeError, ValueError):
            continue
        if not sacc or pident < min_id_val or evalue > max_ev_val:
            continue
        prev = best_by_node.get(node_idx)
        if prev is None or (bitscore, -evalue, pident) > (prev[3], -prev[2], prev[1]):
            best_by_node[node_idx] = (sacc, pident, evalue, bitscore)

    return {node_idx: (sacc, pident) for node_idx, (sacc, pident, _ev, _bs) in best_by_node.items()}


@dataclass
class DatabaseFetchResult:
    """Normalized columns and summary statistics returned by ``fetch_database_metadata``."""

    columns: dict[str, dict[str, Any]]
    selected_groups: list[str]
    total_target_nodes: int
    matched_nodes: int
    unmatched_nodes: int
    counts_by_method: dict[str, int] = field(default_factory=dict)
    cache_hits: int = 0
    network_queries: int = 0
    warnings: list[str] = field(default_factory=list)


def _method_tag_for_namespace(namespace: str, *, via_md5: bool = False, via_ncbi: bool = False) -> str:
    if via_md5:
        return "uniparc_md5"
    if via_ncbi:
        return "ncbi_esummary"
    if namespace == NS_UNIPROT:
        return "uniprot_id"
    if namespace == NS_UNIPARC:
        return "uniparc_id"
    if namespace == NS_REFSEQ:
        return "refseq_via_uniprot"
    if namespace == NS_GENBANK:
        return "genbank_via_uniprot"
    if namespace == NS_PDB:
        return "pdb_via_uniprot"
    return "matched"


def fetch_database_metadata(
    identities: Sequence[ResolvedIdentity],
    selected_groups: Sequence[str] | None = None,
    *,
    full_headers: Sequence[str] | None = None,
    sequences_map: Mapping[str, str] | None = None,
    use_ncbi_fallback: bool = True,
    use_ncbi_efetch: bool = True,
    lca_taxonomy: bool = False,
    max_workers: int = DEFAULT_UNIPROT_MAX_WORKERS,
    local_blast_db: str | None = None,
    blast_min_identity: float = DEFAULT_BLAST_MIN_IDENTITY,
    blast_max_evalue: float = DEFAULT_BLAST_MAX_EVALUE,
    blastp_dir: str | None = None,
    bypass_cache: bool = False,
    verify_sequences: bool = False,
    cache: MetadataCache | None = None,
    cache_path: str | None = None,
    ncbi_api_key: str | None = None,
    http_client: PoliteHttpClient | None = None,
    job: Any = None,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
) -> DatabaseFetchResult:
    """Execute the full Layer 2 -> Layer 3 metadata enrichment pipeline.

    ``progress_callback(stage, completed, total, message)`` receives live stage
    updates suitable for forwarding over SSE and updating ``JobHandle.progress``.
    """
    ordered_groups = validate_field_groups(selected_groups)
    want_uniref = "uniref" in ordered_groups
    want_ncbi_efetch = (
        bool(use_ncbi_fallback)
        and bool(use_ncbi_efetch)
        and bool(set(ordered_groups) & {"core", "function", "domains"})
    )
    local_blast_db_clean = str(local_blast_db or "").strip() or None

    # Build monotonic overall progress bands (percent 2..99) weighted across the
    # stages actually active for this dataset so the bar fills smoothly from 2%
    # to 99% regardless of whether the user fetches UniProt IDs, GenBank+NCBI,
    # exact-sequence MD5s, local BLASTp rescue, or UniRef clusters.
    has_primary = any(
        ident.db_namespace in UNIPROT_DIRECT_NAMESPACES and ident.query_id
        for ident in identities
    )
    has_direct_md5 = any(
        ident.db_namespace == NS_UNIPARC_MD5 and ident.query_id
        for ident in identities
    )
    has_fallback_md5 = any(
        ident.fallback_md5 and ident.db_namespace in UNIPROT_DIRECT_NAMESPACES
        for ident in identities
    )
    has_header_fallback = any(
        ident.db_namespace == NS_UNIPARC_MD5
        and ident.fallback_header_namespace in UNIPROT_DIRECT_NAMESPACES
        and ident.fallback_header_id
        for ident in identities
    )
    has_ncbi = bool(use_ncbi_fallback) and any(
        (ident.db_namespace in NCBI_FALLBACK_NAMESPACES and ident.query_id)
        or (ident.fallback_header_namespace in NCBI_FALLBACK_NAMESPACES and ident.fallback_header_id)
        for ident in identities
    )

    stage_weights: list[tuple[str, float]] = []
    if has_primary:
        stage_weights.append(("uniprot_primary", 65.0))
    if has_direct_md5:
        stage_weights.append(("uniparc_md5", 45.0 if not has_primary else 20.0))
        stage_weights.append(("uniprot_from_md5", 25.0 if not has_primary else 10.0))
    elif has_fallback_md5:
        stage_weights.append(("uniparc_md5", 8.0))
        stage_weights.append(("uniprot_from_md5", 4.0))
    if has_header_fallback:
        stage_weights.append(("uniprot_fallback", 6.0))
    if has_ncbi:
        stage_weights.append(("ncbi_fallback", 10.0))
        if want_ncbi_efetch:
            stage_weights.append(("ncbi_genpept", 8.0))
        stage_weights.append(("ncbi_taxonomy", 6.0))
    if local_blast_db_clean:
        stage_weights.append(("local_blastp", 12.0))
        stage_weights.append(("local_blastp_resolve", 8.0))
    if want_uniref:
        stage_weights.append(("uniref90", 7.0))
        stage_weights.append(("uniref50", 7.0))

    _STAGE_BANDS: dict[str, tuple[float, float]] = {}
    weight_sum = sum(w for _, w in stage_weights) or 1.0
    cursor = 2.0
    span = 96.5  # 2.0% -> 98.5% across network/local stages
    for stage_name, weight in stage_weights:
        next_cursor = cursor + span * (weight / weight_sum)
        _STAGE_BANDS[stage_name] = (cursor, next_cursor)
        cursor = next_cursor
    _STAGE_BANDS["normalize"] = (98.5, 99.0)
    _last_pct = 2.0
    progress_lock = threading.Lock()
    fetch_lock = threading.Lock()

    def emit(stage: str, completed: float, total: float, message: str) -> None:
        nonlocal _last_pct
        if progress_callback is None:
            return
        with progress_lock:
            start, end = _STAGE_BANDS.get(stage, (_last_pct, min(99.0, _last_pct + 5.0)))
            frac = 1.0 if total <= 0 else max(0.0, min(1.0, float(completed) / float(total)))
            pct = max(_last_pct, start + (end - start) * frac)
            _last_pct = min(99.0, pct)
            progress_callback(stage, int(round(_last_pct)), 100, message)

    if not identities:
        return DatabaseFetchResult(
            columns=build_normalized_columns(
                identities, {}, ordered_groups, full_headers=full_headers, sequences_map=sequences_map
            ),
            selected_groups=ordered_groups,
            total_target_nodes=0,
            matched_nodes=0,
            unmatched_nodes=0,
        )

    cache_obj = cache if cache is not None else MetadataCache(cache_path or default_cache_db_path())
    http = http_client if http_client is not None else PoliteHttpClient()
    uniprot = UniProtIdMappingProvider(http)
    uniparc = UniParcChecksumProvider(http)
    ncbi = NcbiProteinProvider(http, api_key=ncbi_api_key)

    cache_hits = 0
    network_queries = 0
    provider_failures = 0
    warnings: list[str] = []

    def _format_errors(errors: Sequence[str]) -> str:
        if not errors:
            return "unknown error"
        head = "; ".join(errors[:2])
        if len(errors) > 2:
            head += f" (+{len(errors) - 2} more)"
        return head

    # Cached raw lookups accumulated across stages:
    # (namespace, query_id) -> list[raw UniProt TSV dict]
    uniprot_hits: dict[tuple[str, str], list[dict[str, Any]]] = {}
    # md5 -> UniParc entry dict | None
    uniparc_hits: dict[str, dict[str, Any] | None] = {}
    # accession -> NCBI esummary dict | None
    ncbi_hits: dict[str, dict[str, Any] | None] = {}
    # accession -> parsed NCBI GenPept GBSeq dict | None
    ncbi_genpept_hits: dict[str, dict[str, Any] | None] = {}
    # taxid -> list[(rank, sci_name)]
    ncbi_tax_hits: dict[str, list[tuple[str, str]]] = {}

    uniprot_provider_key = uniprot_cache_provider(verify_sequences)
    uniprot_fields = UNIPROT_ALL_FIELDS_WITH_SEQUENCE if verify_sequences else UNIPROT_ALL_FIELDS

    def _fetch_uniprot_batch(
        namespace: str,
        ids: Sequence[str],
        stage_label: str,
        *,
        sub_offset: int = 0,
        sub_total: int | None = None,
        display_label: str | None = None,
        unit_label: str = "IDs",
    ) -> None:
        nonlocal cache_hits, network_queries, provider_failures
        label = display_label or f"UniProtKB ({namespace})"
        unit = unit_label or "IDs"
        unit_singular = "accession" if unit == "accessions" else "ID"
        with fetch_lock:
            unique = [q for q in dict.fromkeys(ids) if q and (namespace, q) not in uniprot_hits]
        if not unique:
            return
        cached = {} if bypass_cache else cache_obj.get_many(uniprot_provider_key, namespace, unique)
        with fetch_lock:
            for qid, rows in cached.items():
                uniprot_hits[(namespace, qid)] = list(rows) if isinstance(rows, list) else []
            cache_hits += len(cached)
        missing = [q for q in unique if q not in cached]
        denom = sub_total if sub_total is not None else len(unique)
        if cached:
            emit(
                stage_label,
                sub_offset + len(cached),
                denom,
                f"{label}: {len(cached):,} cached, {len(missing):,} to query...",
            )
        if not missing:
            return
        emit(
            stage_label,
            sub_offset + len(cached),
            denom,
            f"Querying {label}: {len(missing):,} {unit}...",
        )

        saved_missing = 0
        processed_missing = 0
        failed_missing = 0
        failed_errors: list[str] = []

        def _on_chunk_result(chunk_dict: dict[str, list[dict[str, str]]], _done: int, _tot: int) -> None:
            nonlocal network_queries, saved_missing, processed_missing
            # Persist every completed chunk to SQLite immediately so progress survives cancellation/errors.
            cache_obj.put_many(uniprot_provider_key, namespace, chunk_dict)
            with fetch_lock:
                network_queries += len(chunk_dict)
                saved_missing += len(chunk_dict)
                processed_missing += len(chunk_dict)
                for qid, rows in chunk_dict.items():
                    uniprot_hits[(namespace, qid)] = rows
                cur_saved = saved_missing
                cur_processed = processed_missing
                cur_failed = failed_missing
            if cur_failed > 0:
                msg = f"{label}: {cur_saved:,}/{len(missing):,} {unit} saved ({cur_failed:,} failed)..."
            else:
                msg = f"{label}: {cur_saved:,}/{len(missing):,} {unit} saved..."
            emit(stage_label, sub_offset + len(cached) + cur_processed, denom, msg)

        def _on_chunk_error(failed_ids: list[str], error: Exception) -> None:
            nonlocal provider_failures, processed_missing, failed_missing
            with fetch_lock:
                provider_failures += 1
                processed_missing += len(failed_ids)
                failed_missing += len(failed_ids)
                err_text = str(error)
                if err_text not in failed_errors:
                    failed_errors.append(err_text)
                cur_processed = processed_missing
                cur_failed = failed_missing
            emit(
                stage_label,
                sub_offset + len(cached) + cur_processed,
                denom,
                f"{label}: {cur_failed:,} {unit_singular}(s) failed; continuing ({cur_processed:,}/{len(missing):,})...",
            )

        def _on_status(done_est: float, _tot: int, msg: str) -> None:
            emit(stage_label, sub_offset + len(cached) + done_est, denom, msg)

        try:
            uniprot.map_to_uniprotkb(
                namespace,
                missing,
                fields=uniprot_fields,
                max_workers=max_workers,
                display_label=label,
                unit_label=unit,
                job=job,
                on_chunk_result=_on_chunk_result,
                on_chunk_error=_on_chunk_error,
                on_status=_on_status,
            )
        except JobCancelled:
            raise
        except Exception as error:
            with fetch_lock:
                provider_failures += 1
                remaining = max(0, len(missing) - processed_missing)
                failed_missing += remaining if remaining > 0 else len(missing)
                err_text = str(error)
                if err_text not in failed_errors:
                    failed_errors.append(err_text)

        if failed_missing > 0:
            with fetch_lock:
                warnings.append(
                    f"{label} failed for {failed_missing:,}/{len(missing):,} {unit_singular}(s): "
                    f"{_format_errors(failed_errors)}"
                )

    def _fetch_ncbi_enrichment(
        accessions: Sequence[str],
        *,
        summary_stage: str = "ncbi_fallback",
        genpept_stage: str = "ncbi_genpept",
        tax_stage: str = "ncbi_taxonomy",
    ) -> None:
        nonlocal cache_hits, network_queries, provider_failures
        unique_ncbi = list(dict.fromkeys(a for a in accessions if a))
        if not unique_ncbi:
            return

        # 1. NCBI esummary
        pending_sum = [a for a in unique_ncbi if a not in ncbi_hits]
        if pending_sum:
            _check_cancelled(job)
            cached_ncbi = {} if bypass_cache else cache_obj.get_many("ncbi_protein", "protein", pending_sum)
            ncbi_hits.update(cached_ncbi)
            cache_hits += len(cached_ncbi)
            missing_ncbi = [a for a in pending_sum if a not in cached_ncbi]
            if missing_ncbi:
                emit(
                    summary_stage,
                    len(cached_ncbi),
                    len(pending_sum),
                    f"Querying NCBI E-utilities ({len(missing_ncbi):,} IDs)...",
                )
                ncbi_processed = 0
                ncbi_failed = 0
                ncbi_errors: list[str] = []
                try:
                    def _on_ncbi_batch(batch_dict: dict[str, dict[str, Any] | None], done: int, tot: int) -> None:
                        nonlocal network_queries, ncbi_processed
                        network_queries += len(batch_dict)
                        ncbi_processed += len(batch_dict)
                        ncbi_hits.update(batch_dict)
                        cache_obj.put_many("ncbi_protein", "protein", batch_dict)
                        emit(
                            summary_stage,
                            len(cached_ncbi) + done,
                            len(pending_sum),
                            f"NCBI protein fallback: {done:,}/{tot:,}...",
                        )

                    def _on_ncbi_error(failed_ids: list[str], error: Exception) -> None:
                        nonlocal provider_failures, ncbi_processed, ncbi_failed
                        provider_failures += 1
                        ncbi_processed += len(failed_ids)
                        ncbi_failed += len(failed_ids)
                        err_text = str(error)
                        if err_text not in ncbi_errors:
                            ncbi_errors.append(err_text)
                        emit(
                            summary_stage,
                            len(cached_ncbi) + ncbi_processed,
                            len(pending_sum),
                            f"NCBI protein fallback: {ncbi_failed:,} ID(s) failed; continuing...",
                        )

                    ncbi.lookup_proteins(
                        missing_ncbi,
                        job=job,
                        on_batch_result=_on_ncbi_batch,
                        on_batch_error=_on_ncbi_error,
                    )
                except JobCancelled:
                    raise
                except Exception as error:
                    provider_failures += 1
                    remaining = max(0, len(missing_ncbi) - ncbi_processed)
                    ncbi_failed += remaining if remaining > 0 else len(missing_ncbi)
                    err_text = str(error)
                    if err_text not in ncbi_errors:
                        ncbi_errors.append(err_text)
                if ncbi_failed > 0:
                    warnings.append(
                        f"NCBI fallback failed for {ncbi_failed:,}/{len(missing_ncbi):,} ID(s): "
                        f"{_format_errors(ncbi_errors)}"
                    )

        # 2. Optional NCBI efetch GenPept GBSeq XML for accessions resolved by esummary
        if want_ncbi_efetch:
            genpept_needed = [
                a for a in unique_ncbi
                if ncbi_hits.get(a) is not None and a not in ncbi_genpept_hits
            ]
            if genpept_needed:
                _check_cancelled(job)
                cached_gp = {} if bypass_cache else cache_obj.get_many("ncbi_genpept", "protein", genpept_needed)
                ncbi_genpept_hits.update(cached_gp)
                cache_hits += len(cached_gp)
                missing_gp = [a for a in genpept_needed if a not in cached_gp]
                if missing_gp:
                    emit(
                        genpept_stage,
                        len(cached_gp),
                        len(genpept_needed),
                        f"Querying NCBI GenPept XML ({len(missing_gp):,} IDs)...",
                    )
                    gp_processed = 0
                    gp_failed = 0
                    gp_errors: list[str] = []
                    try:
                        def _on_gp_batch(batch_dict: dict[str, dict[str, Any] | None], done: int, tot: int) -> None:
                            nonlocal network_queries, gp_processed
                            network_queries += len(batch_dict)
                            gp_processed += len(batch_dict)
                            ncbi_genpept_hits.update(batch_dict)
                            cache_obj.put_many("ncbi_genpept", "protein", batch_dict)
                            emit(
                                genpept_stage,
                                len(cached_gp) + done,
                                len(genpept_needed),
                                f"NCBI GenPept annotations: {done:,}/{tot:,}...",
                            )

                        def _on_gp_error(failed_ids: list[str], error: Exception) -> None:
                            nonlocal provider_failures, gp_processed, gp_failed
                            provider_failures += 1
                            gp_processed += len(failed_ids)
                            gp_failed += len(failed_ids)
                            err_text = str(error)
                            if err_text not in gp_errors:
                                gp_errors.append(err_text)
                            emit(
                                genpept_stage,
                                len(cached_gp) + gp_processed,
                                len(genpept_needed),
                                f"NCBI GenPept annotations: {gp_failed:,} ID(s) failed; continuing...",
                            )

                        ncbi.lookup_genpept_xml(
                            missing_gp,
                            job=job,
                            on_batch_result=_on_gp_batch,
                            on_batch_error=_on_gp_error,
                        )
                    except JobCancelled:
                        raise
                    except Exception as error:
                        provider_failures += 1
                        remaining = max(0, len(missing_gp) - gp_processed)
                        gp_failed += remaining if remaining > 0 else len(missing_gp)
                        err_text = str(error)
                        if err_text not in gp_errors:
                            gp_errors.append(err_text)
                    if gp_failed > 0:
                        warnings.append(
                            f"NCBI GenPept efetch failed for {gp_failed:,}/{len(missing_gp):,} ID(s): "
                            f"{_format_errors(gp_errors)}"
                        )

        # 3. NCBI Taxonomy XML for discovered taxids
        taxids_needed = list(dict.fromkeys(
            str(entry.get("taxid") or "").strip()
            for entry in ncbi_hits.values()
            if entry
            and str(entry.get("taxid") or "").strip().isdigit()
            and int(str(entry.get("taxid"))) > 0
            and str(entry.get("taxid") or "").strip() not in ncbi_tax_hits
        ))
        if taxids_needed:
            _check_cancelled(job)
            cached_tax = {} if bypass_cache else cache_obj.get_many("ncbi_taxonomy", "taxonomy", taxids_needed)
            for tid, pairs in cached_tax.items():
                ncbi_tax_hits[tid] = [(str(r), str(n)) for r, n in pairs]
            cache_hits += len(cached_tax)
            missing_tax = [t for t in taxids_needed if t not in cached_tax]
            if missing_tax:
                emit(
                    tax_stage,
                    len(cached_tax),
                    len(taxids_needed),
                    f"Querying NCBI Taxonomy ({len(missing_tax):,} taxa)...",
                )
                tax_processed = 0
                tax_failed = 0
                tax_errors: list[str] = []
                try:
                    def _on_tax_batch(batch_dict: dict[str, list[tuple[str, str]]], done: int, tot: int) -> None:
                        nonlocal network_queries, tax_processed
                        network_queries += len(batch_dict)
                        tax_processed += len(batch_dict)
                        ncbi_tax_hits.update(batch_dict)
                        cache_obj.put_many("ncbi_taxonomy", "taxonomy", batch_dict)
                        emit(
                            tax_stage,
                            len(cached_tax) + done,
                            len(taxids_needed),
                            f"NCBI Taxonomy: {done:,}/{tot:,} taxa...",
                        )

                    def _on_tax_error(failed_ids: list[str], error: Exception) -> None:
                        nonlocal provider_failures, tax_processed, tax_failed
                        provider_failures += 1
                        tax_processed += len(failed_ids)
                        tax_failed += len(failed_ids)
                        err_text = str(error)
                        if err_text not in tax_errors:
                            tax_errors.append(err_text)
                        emit(
                            tax_stage,
                            len(cached_tax) + tax_processed,
                            len(taxids_needed),
                            f"NCBI Taxonomy: {tax_failed:,} taxa failed; continuing...",
                        )

                    ncbi.lookup_taxonomy(
                        missing_tax,
                        job=job,
                        on_batch_result=_on_tax_batch,
                        on_batch_error=_on_tax_error,
                    )
                except JobCancelled:
                    raise
                except Exception as error:
                    provider_failures += 1
                    remaining = max(0, len(missing_tax) - tax_processed)
                    tax_failed += remaining if remaining > 0 else len(missing_tax)
                    err_text = str(error)
                    if err_text not in tax_errors:
                        tax_errors.append(err_text)
                if tax_failed > 0:
                    warnings.append(
                        f"NCBI taxonomy lookup failed for {tax_failed:,}/{len(missing_tax):,} taxid(s): "
                        f"{_format_errors(tax_errors)}"
                    )

    # --- Stage 1: Primary header / column ID queries via UniProtKB ---
    by_ns: dict[str, list[str]] = {}
    for ident in identities:
        if ident.db_namespace in UNIPROT_DIRECT_NAMESPACES and ident.query_id:
            by_ns.setdefault(ident.db_namespace, []).append(ident.query_id)

    primary_total = sum(len(set(qids)) for qids in by_ns.values())
    primary_offset = 0
    for ns, qids in by_ns.items():
        _check_cancelled(job)
        ns_count = len(set(qids))
        _fetch_uniprot_batch(ns, qids, "uniprot_primary", sub_offset=primary_offset, sub_total=primary_total)
        primary_offset += ns_count

    # --- Stage 2: Exact-sequence MD5 lookup via UniParc ---
    md5_needed: list[str] = []
    for ident in identities:
        if ident.db_namespace == NS_UNIPARC_MD5 and ident.query_id:
            md5_needed.append(ident.query_id)
        elif (
            ident.fallback_md5
            and ident.db_namespace in UNIPROT_DIRECT_NAMESPACES
            and not uniprot_hits.get((ident.db_namespace, ident.query_id))
        ):
            md5_needed.append(ident.fallback_md5)

    unique_md5s = list(dict.fromkeys(md5_needed))
    if unique_md5s:
        _check_cancelled(job)
        cached_up = {} if bypass_cache else cache_obj.get_many("uniparc_md5", NS_UNIPARC_MD5, unique_md5s)
        uniparc_hits.update(cached_up)
        cache_hits += len(cached_up)
        missing_md5s = [m for m in unique_md5s if m not in cached_up]
        if missing_md5s:
            emit(
                "uniparc_md5",
                len(cached_up),
                len(unique_md5s),
                f"Querying UniParc by sequence MD5 ({len(missing_md5s):,})...",
            )
            md5_processed = 0
            md5_failed = 0
            md5_errors: list[str] = []

            def _on_md5_batch(batch_dict: dict[str, dict[str, Any] | None], done: int, tot: int) -> None:
                nonlocal network_queries, md5_processed
                network_queries += len(batch_dict)
                md5_processed += len(batch_dict)
                uniparc_hits.update(batch_dict)
                cache_obj.put_many("uniparc_md5", NS_UNIPARC_MD5, batch_dict)
                emit(
                    "uniparc_md5",
                    len(cached_up) + done,
                    len(unique_md5s),
                    f"UniParc sequence MD5: {done:,}/{tot:,}...",
                )

            def _on_md5_error(failed_ids: list[str], error: Exception) -> None:
                nonlocal provider_failures, md5_processed, md5_failed
                provider_failures += 1
                md5_processed += len(failed_ids)
                md5_failed += len(failed_ids)
                err_text = str(error)
                if err_text not in md5_errors:
                    md5_errors.append(err_text)
                emit(
                    "uniparc_md5",
                    len(cached_up) + md5_processed,
                    len(unique_md5s),
                    f"UniParc sequence MD5: {md5_failed:,} sequence(s) failed; continuing...",
                )

            try:
                uniparc.lookup_md5s(
                    missing_md5s,
                    job=job,
                    on_batch_result=_on_md5_batch,
                    on_batch_error=_on_md5_error,
                )
            except JobCancelled:
                raise
            except Exception as error:
                provider_failures += 1
                remaining = max(0, len(missing_md5s) - md5_processed)
                md5_failed += remaining if remaining > 0 else len(missing_md5s)
                err_text = str(error)
                if err_text not in md5_errors:
                    md5_errors.append(err_text)
            if md5_failed > 0:
                warnings.append(
                    f"UniParc MD5 lookup failed for {md5_failed:,}/{len(missing_md5s):,} sequence(s): "
                    f"{_format_errors(md5_errors)}"
                )

        # Fetch full UniProtKB entries for prioritized active accessions linked from UniParc.
        # Capping per-entry expansion keeps conserved/redundant sequences from turning a
        # modest node count into tens of thousands of TrEMBL queries while still
        # prioritizing 6-character Swiss-Prot accessions and warm cache entries.
        uniparc_ac_limit = (
            UNIPARC_LCA_MAX_ACCESSIONS_PER_ENTRY
            if lca_taxonomy
            else UNIPARC_MAX_ACCESSIONS_PER_ENTRY
        )
        oversized_acs: list[str] = []
        for entry in uniparc_hits.values():
            if not entry:
                continue
            raw_acs = [
                str(ac).strip()
                for ac in (entry.get("uniProtKBAccessions") or ())
                if str(ac).strip()
            ]
            if len(dict.fromkeys(raw_acs)) > uniparc_ac_limit:
                oversized_acs.extend(raw_acs)

        cached_md5_acs: set[str] = set()
        if oversized_acs:
            with fetch_lock:
                cached_md5_acs.update(
                    qid for (ns, qid), rows in uniprot_hits.items()
                    if ns == NS_UNIPROT and rows
                )
            if not bypass_cache:
                cached_md5_acs.update(
                    cache_obj.get_cached_ids(
                        uniprot_provider_key,
                        NS_UNIPROT,
                        oversized_acs,
                        non_empty_only=True,
                    )
                )

        md5_uniprot_acs: list[str] = []
        for entry in uniparc_hits.values():
            if not entry:
                continue
            md5_uniprot_acs.extend(
                select_uniparc_uniprot_accessions(
                    entry.get("uniProtKBAccessions") or (),
                    limit=uniparc_ac_limit,
                    cached_accessions=cached_md5_acs,
                )
            )
        if md5_uniprot_acs:
            _check_cancelled(job)
            _fetch_uniprot_batch(
                NS_UNIPROT,
                md5_uniprot_acs,
                "uniprot_from_md5",
                display_label="UniProtKB via UniParc MD5",
                unit_label="accessions",
            )

    # --- Stage 3: Header fallback for sequence_first misses ---
    fb_by_ns: dict[str, list[str]] = {}
    for ident in identities:
        if ident.db_namespace != NS_UNIPARC_MD5:
            continue
        if uniparc_hits.get(ident.query_id) is not None:
            continue
        if ident.fallback_header_namespace in UNIPROT_DIRECT_NAMESPACES and ident.fallback_header_id:
            fb_by_ns.setdefault(ident.fallback_header_namespace, []).append(ident.fallback_header_id)

    fb_total = sum(len(set(qids)) for qids in fb_by_ns.values())
    fb_offset = 0
    for ns, qids in fb_by_ns.items():
        _check_cancelled(job)
        ns_count = len(set(qids))
        _fetch_uniprot_batch(ns, qids, "uniprot_fallback", sub_offset=fb_offset, sub_total=fb_total)
        fb_offset += ns_count

    # --- Stage 4: Optional NCBI E-utilities fallback for still-unmapped RefSeq/GenBank ---
    if use_ncbi_fallback:
        ncbi_needed: list[str] = []
        for ident in identities:
            # Skip if already matched via primary UniProt or MD5 UniParc
            if ident.db_namespace in UNIPROT_DIRECT_NAMESPACES and uniprot_hits.get((ident.db_namespace, ident.query_id)):
                continue
            if ident.db_namespace == NS_UNIPARC_MD5 and uniparc_hits.get(ident.query_id) is not None:
                continue
            if ident.fallback_md5 and uniparc_hits.get(ident.fallback_md5) is not None:
                continue

            if ident.db_namespace in NCBI_FALLBACK_NAMESPACES and ident.query_id:
                ncbi_needed.append(ident.query_id)
            elif (
                ident.fallback_header_namespace in NCBI_FALLBACK_NAMESPACES
                and ident.fallback_header_id
                and not uniprot_hits.get((ident.fallback_header_namespace, ident.fallback_header_id))
            ):
                ncbi_needed.append(ident.fallback_header_id)

        _fetch_ncbi_enrichment(ncbi_needed)

    # --- Resolve winning raw record per node before opt-in local BLASTp / UniRef ---
    # Each entry: dict with kind, raw_record, candidates, ncbi_key, match_method,
    # hit_count, via_md5, match_status
    preliminary: dict[int, dict[str, Any]] = {}
    resolved_uniprot_acs: list[str] = []

    for ident in identities:
        node_idx = ident.node_idx
        chosen: dict[str, Any] | None = None

        # 1. Primary UniProtKB match
        if ident.db_namespace in UNIPROT_DIRECT_NAMESPACES:
            cands = uniprot_hits.get((ident.db_namespace, ident.query_id)) or []
            best = select_best_uniprot_record(cands)
            if best is not None:
                chosen = {
                    "kind": "uniprot",
                    "raw_record": best,
                    "candidates": cands,
                    "ncbi_key": "",
                    "match_method": _method_tag_for_namespace(ident.db_namespace),
                    "hit_count": len(cands),
                    "via_md5": False,
                    "match_status": "",
                }

        # 2. Primary or fallback MD5 match via UniParc
        md5_key = ident.query_id if ident.db_namespace == NS_UNIPARC_MD5 else ident.fallback_md5
        if chosen is None and md5_key:
            up_entry = uniparc_hits.get(md5_key)
            if up_entry is not None:
                linked_acs = list(dict.fromkeys(
                    str(ac).strip()
                    for ac in (up_entry.get("uniProtKBAccessions") or ())
                    if str(ac).strip()
                ))
                ac_cands: list[dict[str, Any]] = []
                for ac in linked_acs:
                    ac_cands.extend(uniprot_hits.get((NS_UNIPROT, ac)) or [])
                best = select_best_uniprot_record(ac_cands)
                if best is not None:
                    chosen = {
                        "kind": "uniprot",
                        "raw_record": best,
                        "candidates": ac_cands,
                        "ncbi_key": "",
                        "match_method": "uniparc_md5",
                        "hit_count": max(len(ac_cands), len(linked_acs)),
                        "via_md5": True,
                        "match_status": "",
                    }
                else:
                    chosen = {
                        "kind": "uniparc_only",
                        "raw_record": up_entry,
                        "candidates": [],
                        "ncbi_key": "",
                        "match_method": "uniparc_md5_only",
                        "hit_count": 1,
                        "via_md5": True,
                        "match_status": "",
                    }

        # 3. Header fallback for sequence_first misses
        if chosen is None and ident.fallback_header_namespace in UNIPROT_DIRECT_NAMESPACES and ident.fallback_header_id:
            cands = uniprot_hits.get((ident.fallback_header_namespace, ident.fallback_header_id)) or []
            best = select_best_uniprot_record(cands)
            if best is not None:
                chosen = {
                    "kind": "uniprot",
                    "raw_record": best,
                    "candidates": cands,
                    "ncbi_key": "",
                    "match_method": _method_tag_for_namespace(ident.fallback_header_namespace),
                    "hit_count": len(cands),
                    "via_md5": False,
                    "match_status": "",
                }

        # 4. NCBI fallback
        if chosen is None and use_ncbi_fallback:
            ncbi_key = None
            if ident.db_namespace in NCBI_FALLBACK_NAMESPACES and ident.query_id:
                ncbi_key = ident.query_id
            elif ident.fallback_header_namespace in NCBI_FALLBACK_NAMESPACES and ident.fallback_header_id:
                ncbi_key = ident.fallback_header_id
            if ncbi_key and ncbi_hits.get(ncbi_key) is not None:
                chosen = {
                    "kind": "ncbi",
                    "raw_record": ncbi_hits[ncbi_key],
                    "candidates": [],
                    "ncbi_key": ncbi_key,
                    "match_method": "ncbi_esummary",
                    "hit_count": 1,
                    "via_md5": False,
                    "match_status": "",
                }

        if chosen is not None:
            preliminary[node_idx] = chosen
            if chosen["kind"] == "uniprot":
                ac = str(chosen["raw_record"].get("Entry") or "").strip()
                if ac:
                    resolved_uniprot_acs.append(ac)

    # --- Stage 4b: Opt-in local offline BLASTp homology rescue for still-unmatched nodes ---
    if local_blast_db_clean:
        unmatched_seqs: list[tuple[int, str]] = []
        if full_headers is not None and sequences_map:
            for ident in identities:
                if ident.node_idx in preliminary:
                    continue
                if 0 <= ident.node_idx < len(full_headers):
                    seq = clean_protein_sequence(
                        lookup_node_sequence(str(full_headers[ident.node_idx]), sequences_map)
                    )
                    if seq:
                        unmatched_seqs.append((ident.node_idx, seq))
        if unmatched_seqs:
            _check_cancelled(job)
            emit(
                "local_blastp",
                0,
                len(unmatched_seqs),
                f"Running local BLASTp rescue for {len(unmatched_seqs):,} unmatched node(s)...",
            )
            cache_base_dir = (
                os.path.dirname(cache_obj.db_path)
                if cache_obj.db_path
                else default_database_metadata_dir()
            )
            blast_cache_root = os.path.join(cache_base_dir, "blast_dbs")
            blast_hits: dict[int, tuple[str, float]] = {}
            try:
                blast_hits = _run_local_blastp_rescue(
                    unmatched_seqs,
                    local_blast_db_clean,
                    blast_cache_root=blast_cache_root,
                    min_identity=blast_min_identity,
                    max_evalue=blast_max_evalue,
                    blastp_dir=blastp_dir,
                    job=job,
                )
                emit(
                    "local_blastp",
                    len(unmatched_seqs),
                    len(unmatched_seqs),
                    f"Local BLASTp matched {len(blast_hits):,}/{len(unmatched_seqs):,} unmatched node(s).",
                )
            except JobCancelled:
                raise
            except (BlastError, ValueError, RuntimeError, OSError) as error:
                warnings.append(f"Local BLASTp rescue skipped: {error}")

            if blast_hits:
                parsed_hits: dict[int, tuple[str, str, float]] = {}
                blast_uniprot_by_ns: dict[str, list[str]] = {}
                for node_idx, (sacc, pident) in blast_hits.items():
                    h_ns, h_qid, _src, _conf, _crop = parse_identifier(sacc, source_prefix="local_blastp")
                    if h_ns == NS_NONE or not h_qid:
                        continue
                    parsed_hits[node_idx] = (h_ns, h_qid, pident)
                    if h_ns in UNIPROT_DIRECT_NAMESPACES:
                        blast_uniprot_by_ns.setdefault(h_ns, []).append(h_qid)

                blast_up_total = sum(len(set(qids)) for qids in blast_uniprot_by_ns.values())
                blast_up_offset = 0
                for ns, qids in blast_uniprot_by_ns.items():
                    _check_cancelled(job)
                    ns_count = len(set(qids))
                    _fetch_uniprot_batch(
                        ns,
                        qids,
                        "local_blastp_resolve",
                        sub_offset=blast_up_offset,
                        sub_total=blast_up_total,
                    )
                    blast_up_offset += ns_count

                if use_ncbi_fallback:
                    blast_ncbi_needed = [
                        h_qid
                        for h_ns, h_qid, _pident in parsed_hits.values()
                        if h_ns in NCBI_FALLBACK_NAMESPACES and not uniprot_hits.get((h_ns, h_qid))
                    ]
                    if blast_ncbi_needed:
                        _fetch_ncbi_enrichment(
                            blast_ncbi_needed,
                            summary_stage="local_blastp_resolve",
                            genpept_stage="local_blastp_resolve",
                            tax_stage="local_blastp_resolve",
                        )

                for node_idx, (h_ns, h_qid, pident) in parsed_hits.items():
                    homolog_status = f"homolog_{int(round(pident))}pct"
                    chosen_blast: dict[str, Any] | None = None
                    if h_ns in UNIPROT_DIRECT_NAMESPACES:
                        cands = uniprot_hits.get((h_ns, h_qid)) or []
                        best = select_best_uniprot_record(cands)
                        if best is not None:
                            chosen_blast = {
                                "kind": "uniprot",
                                "raw_record": best,
                                "candidates": cands,
                                "ncbi_key": "",
                                "match_method": "local_blastp",
                                "hit_count": len(cands),
                                "via_md5": False,
                                "match_status": homolog_status,
                            }
                    if chosen_blast is None and use_ncbi_fallback and h_ns in NCBI_FALLBACK_NAMESPACES:
                        if ncbi_hits.get(h_qid) is not None:
                            chosen_blast = {
                                "kind": "ncbi",
                                "raw_record": ncbi_hits[h_qid],
                                "candidates": [],
                                "ncbi_key": h_qid,
                                "match_method": "local_blastp",
                                "hit_count": 1,
                                "via_md5": False,
                                "match_status": homolog_status,
                            }
                    if chosen_blast is not None:
                        preliminary[node_idx] = chosen_blast
                        if chosen_blast["kind"] == "uniprot":
                            ac = str(chosen_blast["raw_record"].get("Entry") or "").strip()
                            if ac:
                                resolved_uniprot_acs.append(ac)

    # --- Stage 5: Optional UniRef90 / UniRef50 lookup ---
    uniref90_map: dict[str, str] = {}
    uniref50_map: dict[str, str] = {}
    if want_uniref and resolved_uniprot_acs:
        unique_acs = list(dict.fromkeys(resolved_uniprot_acs))
        for level, target_map in (("UniRef90", uniref90_map), ("UniRef50", uniref50_map)):
            _check_cancelled(job)
            prov_key = level.lower()
            cached_ur = {} if bypass_cache else cache_obj.get_many(prov_key, NS_UNIPROT, unique_acs)
            target_map.update({k: str(v or "") for k, v in cached_ur.items()})
            cache_hits += len(cached_ur)
            missing_ur = [ac for ac in unique_acs if ac not in cached_ur]
            if missing_ur:
                emit(
                    prov_key,
                    len(cached_ur),
                    len(unique_acs),
                    f"Querying {level} clusters ({len(missing_ur):,} IDs)...",
                )
                saved_ur = 0
                processed_ur = 0
                failed_ur = 0
                ur_errors: list[str] = []
                try:
                    def _on_ur_chunk(
                        chunk_dict: dict[str, str],
                        _done: int,
                        tot: int,
                        _lv=level,
                        _pk=prov_key,
                        _tm=target_map,
                        _c=len(cached_ur),
                    ) -> None:
                        nonlocal network_queries, saved_ur, processed_ur
                        cache_obj.put_many(_pk, NS_UNIPROT, chunk_dict)
                        with fetch_lock:
                            network_queries += len(chunk_dict)
                            saved_ur += len(chunk_dict)
                            processed_ur += len(chunk_dict)
                            _tm.update(chunk_dict)
                            cur_saved = saved_ur
                            cur_processed = processed_ur
                        emit(_pk, _c + cur_processed, len(unique_acs), f"{_lv} clusters: {cur_saved:,}/{tot:,}...")

                    def _on_ur_error(
                        failed_ids: list[str],
                        error: Exception,
                        _lv=level,
                        _pk=prov_key,
                        _c=len(cached_ur),
                    ) -> None:
                        nonlocal provider_failures, processed_ur, failed_ur
                        with fetch_lock:
                            provider_failures += 1
                            processed_ur += len(failed_ids)
                            failed_ur += len(failed_ids)
                            err_text = str(error)
                            if err_text not in ur_errors:
                                ur_errors.append(err_text)
                            cur_processed = processed_ur
                            cur_failed = failed_ur
                        emit(
                            _pk,
                            _c + cur_processed,
                            len(unique_acs),
                            f"{_lv} clusters: {cur_failed:,} ID(s) failed; continuing...",
                        )

                    def _on_ur_status(
                        done_est: float,
                        _tot: int,
                        msg: str,
                        _pk=prov_key,
                        _c=len(cached_ur),
                    ) -> None:
                        emit(_pk, _c + done_est, len(unique_acs), msg)

                    uniprot.map_uniprot_to_uniref(
                        missing_ur,
                        level=level,
                        max_workers=max_workers,
                        job=job,
                        on_chunk_result=_on_ur_chunk,
                        on_chunk_error=_on_ur_error,
                        on_status=_on_ur_status,
                    )
                except JobCancelled:
                    raise
                except Exception as error:
                    with fetch_lock:
                        provider_failures += 1
                        remaining = max(0, len(missing_ur) - processed_ur)
                        failed_ur += remaining if remaining > 0 else len(missing_ur)
                        err_text = str(error)
                        if err_text not in ur_errors:
                            ur_errors.append(err_text)
                if failed_ur > 0:
                    with fetch_lock:
                        warnings.append(
                            f"{level} cluster lookup failed for {failed_ur:,}/{len(missing_ur):,} ID(s): "
                            f"{_format_errors(ur_errors)}"
                        )

    # Total-failure guard: if zero queries succeeded across the entire run and at
    # least one network provider failed, surface a clean RuntimeError instead of
    # claiming success with 0/N matches.
    if not preliminary and network_queries == 0 and cache_hits == 0 and provider_failures > 0 and warnings:
        raise RuntimeError("; ".join(warnings))

    # --- Stage 6: Normalize into EMAP-SSN columns ---
    emit("normalize", 0, len(identities), "Normalizing metadata columns...")
    node_matches: dict[int, dict[str, Any]] = {}
    method_counts: Counter[str] = Counter()

    for ident in identities:
        node_idx = ident.node_idx
        item = preliminary.get(node_idx)
        if item is None:
            method_counts["unmatched"] += 1
            node_matches[node_idx] = {
                "record": None,
                "match_method": "unmatched",
                "hit_count": 0,
                "matched_via_md5": False,
                "match_status": "",
            }
            continue
        kind = item["kind"]
        raw_rec = item["raw_record"]
        cands = item["candidates"]
        method = item["match_method"]
        hit_count = item["hit_count"]
        via_md5 = item["via_md5"]
        status_override = item["match_status"]

        if kind == "uniprot":
            ac = str(raw_rec.get("Entry") or "").strip()
            norm = normalize_uniprot_record(
                raw_rec,
                uniref90=uniref90_map.get(ac, ""),
                uniref50=uniref50_map.get(ac, ""),
                lca_candidates=cands if (lca_taxonomy and len(cands) > 1) else None,
            )
        elif kind == "uniparc_only":
            norm = normalize_uniparc_only_record(raw_rec)
        else:
            tid = str(raw_rec.get("taxid") or "").strip()
            ncbi_key = item.get("ncbi_key") or ""
            genpept = (
                ncbi_genpept_hits.get(ncbi_key)
                or ncbi_genpept_hits.get(str(raw_rec.get("accessionversion") or "").strip())
                or ncbi_genpept_hits.get(str(raw_rec.get("caption") or "").strip())
            )
            norm = normalize_ncbi_record(
                raw_rec,
                lineage_pairs=ncbi_tax_hits.get(tid),
                genpept=genpept,
            )
        method_counts[method] += 1
        node_matches[node_idx] = {
            "record": norm,
            "match_method": method,
            "hit_count": hit_count,
            "matched_via_md5": via_md5,
            "match_status": status_override,
        }

    columns = build_normalized_columns(
        identities,
        node_matches,
        ordered_groups,
        full_headers=full_headers,
        sequences_map=sequences_map,
    )
    matched_count = sum(1 for info in node_matches.values() if info["record"] is not None)
    unmatched_count = len(identities) - matched_count
    emit("normalize", len(identities), len(identities), "Ready to apply columns.")

    return DatabaseFetchResult(
        columns=columns,
        selected_groups=ordered_groups,
        total_target_nodes=len(identities),
        matched_nodes=matched_count,
        unmatched_nodes=unmatched_count,
        counts_by_method=dict(method_counts),
        cache_hits=cache_hits,
        network_queries=network_queries,
        warnings=warnings,
    )
