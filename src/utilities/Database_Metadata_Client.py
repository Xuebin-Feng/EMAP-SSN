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
from contextlib import contextmanager
from dataclasses import dataclass, field
import gzip
import json
import math
import os
import random
import sqlite3
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from utilities.Database_Identity import (
    NS_GENBANK,
    NS_NONE,
    NS_PDB,
    NS_REFSEQ,
    NS_UNIPARC,
    NS_UNIPARC_MD5,
    NS_UNIPROT,
    ResolvedIdentity,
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
# Direct UniProtKB/UniRef mapping is fast in chunks of 5,000; external namespaces
# (GenBank CDS, RefSeq, PDB, UniParc) run in chunks of 1,000 so progress updates
# steadily and completed chunks persist to the SQLite cache incrementally.
UNIPROT_IDMAP_CHUNK_SIZE = 5_000
UNIPROT_EXTERNAL_CHUNK_SIZE = 1_000
UNIPARC_MD5_BATCH_SIZE = 40
NCBI_ESUMMARY_BATCH_SIZE = 200
NCBI_TAXONOMY_BATCH_SIZE = 200
DEFAULT_HTTP_TIMEOUT_S = 45.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_POLL_TIMEOUT_S = 600.0


def uniprot_chunk_size(from_db: str) -> int:
    """Return a responsive chunk size for UniProt ID mapping from ``from_db``."""
    return UNIPROT_IDMAP_CHUNK_SIZE if from_db == NS_UNIPROT else UNIPROT_EXTERNAL_CHUNK_SIZE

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


def default_cache_db_path(cache_root: str | None = None) -> str:
    """Return the path to the local SQLite database-metadata cache."""
    if not cache_root:
        try:
            import EMAPSSN_Config as cfg
            cache_root = getattr(cfg, "CACHE_DIR", None) or "Cache_Files"
        except Exception:
            cache_root = "Cache_Files"
    return os.path.abspath(os.path.join(cache_root, "Database_Metadata", "cache.sqlite3"))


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
        conn = sqlite3.connect(self.db_path, timeout=15.0)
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
            conn = sqlite3.connect(self.db_path, timeout=15.0)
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

    def _open(self, request: urllib.request.Request, *, follow_redirects: bool = True):
        if follow_redirects:
            if self._opener is not None:
                return self._opener(request, timeout=self.timeout)
            return urllib.request.urlopen(request, timeout=self.timeout)
        if self._no_redirect_opener is not None:
            return self._no_redirect_opener(request, timeout=self.timeout)
        if self._opener is not None:
            return self._opener(request, timeout=self.timeout)
        opener = urllib.request.build_opener(_NoRedirectHandler)
        return opener.open(request, timeout=self.timeout)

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
                with self._open(request, follow_redirects=follow_redirects) as resp:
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
            except (urllib.error.URLError, TimeoutError, OSError) as err:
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
        job: Any = None,
        on_chunk: Callable[[int, int], None] | None = None,
        on_chunk_result: Callable[[dict[str, list[dict[str, str]]], int, int], None] | None = None,
        on_status: Callable[[float, int, str], None] | None = None,
    ) -> dict[str, list[dict[str, str]]]:
        """Map ``query_ids`` from ``from_db`` to UniProtKB rows grouped by ``From``."""
        unique = list(dict.fromkeys(str(q) for q in query_ids if q))
        grouped: dict[str, list[dict[str, str]]] = {q: [] for q in unique}
        canon_map = {q.upper(): q for q in unique}
        step = chunk_size if chunk_size is not None else uniprot_chunk_size(from_db)
        chunks = list(_chunked(unique, step))
        total_chunks = len(chunks)
        done = 0
        total = len(unique)

        for chunk_idx, chunk in enumerate(chunks, 1):
            _check_cancelled(job)
            chunk_label = f"chunk {chunk_idx}/{total_chunks}" if total_chunks > 1 else f"{len(chunk):,} IDs"

            def _phase(phase: str, elapsed: float, _done=done, _cl=chunk_label, _clen=len(chunk)):
                if on_status is None:
                    return
                if phase == "submit":
                    frac = _done + 0.05 * _clen
                    msg = f"UniProtKB ({from_db}) — submitting {_cl} ({_done:,}/{total:,})..."
                elif phase == "poll":
                    # Smooth asymptotic creep from 8% to 82% of the current chunk while waiting on UniProt.
                    sub = 0.08 + 0.74 * (1.0 - math.exp(-max(0.0, elapsed) / 20.0))
                    frac = _done + sub * _clen
                    msg = f"Waiting on UniProtKB ({from_db}) — {_cl} ({int(elapsed)}s elapsed, {_done:,}/{total:,})..."
                else:
                    frac = _done + 0.90 * _clen
                    msg = f"Downloading UniProtKB ({from_db}) — {_cl}..."
                on_status(frac, total, msg)

            rows = self._run_mapping_job(
                from_db, "UniProtKB", chunk, fields=fields, job=job, on_phase=_phase
            )
            chunk_grouped: dict[str, list[dict[str, str]]] = {q: [] for q in chunk}
            for row in rows:
                src = str(row.get("From") or row.get("Entry") or "").strip()
                key = src if src in chunk_grouped else canon_map.get(src.upper())
                if key is not None and key in chunk_grouped:
                    chunk_grouped[key].append(row)
                    grouped[key].append(row)
            done += len(chunk)
            if on_chunk_result is not None:
                on_chunk_result(chunk_grouped, done, total)
            if on_chunk is not None:
                on_chunk(done, total)
        return grouped

    def map_uniprot_to_uniref(
        self,
        accessions: Sequence[str],
        *,
        level: str = "UniRef90",
        chunk_size: int | None = None,
        job: Any = None,
        on_chunk: Callable[[int, int], None] | None = None,
        on_chunk_result: Callable[[dict[str, str], int, int], None] | None = None,
        on_status: Callable[[float, int, str], None] | None = None,
    ) -> dict[str, str]:
        """Map UniProtKB accessions to ``UniRef90`` or ``UniRef50`` cluster IDs."""
        unique = list(dict.fromkeys(str(a) for a in accessions if a))
        result: dict[str, str] = {a: "" for a in unique}
        canon_map = {a.upper(): a for a in unique}
        step = chunk_size if chunk_size is not None else UNIPROT_IDMAP_CHUNK_SIZE
        chunks = list(_chunked(unique, step))
        total_chunks = len(chunks)
        done = 0
        total = len(unique)

        for chunk_idx, chunk in enumerate(chunks, 1):
            _check_cancelled(job)
            chunk_label = f"chunk {chunk_idx}/{total_chunks}" if total_chunks > 1 else f"{len(chunk):,} IDs"

            def _phase(phase: str, elapsed: float, _done=done, _cl=chunk_label, _clen=len(chunk)):
                if on_status is None:
                    return
                if phase == "submit":
                    frac = _done + 0.05 * _clen
                    msg = f"{level} clusters — submitting {_cl} ({_done:,}/{total:,})..."
                elif phase == "poll":
                    sub = 0.08 + 0.74 * (1.0 - math.exp(-max(0.0, elapsed) / 15.0))
                    frac = _done + sub * _clen
                    msg = f"Waiting on {level} clusters — {_cl} ({int(elapsed)}s elapsed, {_done:,}/{total:,})..."
                else:
                    frac = _done + 0.90 * _clen
                    msg = f"Downloading {level} clusters — {_cl}..."
                on_status(frac, total, msg)

            rows = self._run_mapping_job(
                NS_UNIPROT, level, chunk, fields=("id",), job=job, on_phase=_phase
            )
            chunk_out: dict[str, str] = {a: "" for a in chunk}
            for row in rows:
                src = str(row.get("From") or "").strip()
                cluster_id = str(row.get("Cluster ID") or row.get("id") or "").strip()
                key = src if src in chunk_out else canon_map.get(src.upper())
                if key is not None and key in chunk_out and cluster_id and not chunk_out[key]:
                    chunk_out[key] = cluster_id
                    result[key] = cluster_id
            done += len(chunk)
            if on_chunk_result is not None:
                on_chunk_result(chunk_out, done, total)
            if on_chunk is not None:
                on_chunk(done, total)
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
    ) -> dict[str, dict[str, Any] | None]:
        """Resolve uppercase 32-char MD5 checksums to compact UniParc records."""
        unique = list(dict.fromkeys(str(m).strip().upper() for m in md5_list if m))
        results: dict[str, dict[str, Any] | None] = {m: None for m in unique}
        done = 0
        total = len(unique)

        for batch in _chunked(unique, UNIPARC_MD5_BATCH_SIZE):
            _check_cancelled(job)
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
            batch_out: dict[str, list[tuple[str, str]]] = {t: [] for t in batch}
            try:
                root = ET.fromstring(body.decode("utf-8", errors="replace"))
            except ET.ParseError:
                done += len(batch)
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

    # Build monotonic overall progress bands (percent 2..99) weighted across the
    # stages actually active for this dataset so the bar fills smoothly from 2%
    # to 99% regardless of whether the user fetches UniProt IDs, GenBank+NCBI,
    # exact-sequence MD5s, or UniRef clusters.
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
        stage_weights.append(("ncbi_fallback", 14.0))
        stage_weights.append(("ncbi_taxonomy", 6.0))
    if want_uniref:
        stage_weights.append(("uniref90", 7.0))
        stage_weights.append(("uniref50", 7.0))

    _STAGE_BANDS: dict[str, tuple[float, float]] = {}
    weight_sum = sum(w for _, w in stage_weights) or 1.0
    cursor = 2.0
    span = 96.5  # 2.0% -> 98.5% across network stages
    for stage_name, weight in stage_weights:
        next_cursor = cursor + span * (weight / weight_sum)
        _STAGE_BANDS[stage_name] = (cursor, next_cursor)
        cursor = next_cursor
    _STAGE_BANDS["normalize"] = (98.5, 99.0)
    _last_pct = 2.0

    def emit(stage: str, completed: float, total: float, message: str) -> None:
        nonlocal _last_pct
        if progress_callback is None:
            return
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
    warnings: list[str] = []

    # Cached raw lookups accumulated across stages:
    # (namespace, query_id) -> list[raw UniProt TSV dict]
    uniprot_hits: dict[tuple[str, str], list[dict[str, Any]]] = {}
    # md5 -> UniParc entry dict | None
    uniparc_hits: dict[str, dict[str, Any] | None] = {}
    # accession -> NCBI esummary dict | None
    ncbi_hits: dict[str, dict[str, Any] | None] = {}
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
    ) -> None:
        nonlocal cache_hits, network_queries
        unique = [q for q in dict.fromkeys(ids) if q and (namespace, q) not in uniprot_hits]
        if not unique:
            return
        cached = {} if bypass_cache else cache_obj.get_many(uniprot_provider_key, namespace, unique)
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
                f"UniProtKB ({namespace}): {len(cached):,} cached, {len(missing):,} to query...",
            )
        if not missing:
            return
        emit(
            stage_label,
            sub_offset + len(cached),
            denom,
            f"Querying UniProtKB ({namespace}): {len(missing):,} IDs...",
        )

        def _on_chunk_result(chunk_dict: dict[str, list[dict[str, str]]], done: int, _tot: int) -> None:
            nonlocal network_queries
            network_queries += len(chunk_dict)
            for qid, rows in chunk_dict.items():
                uniprot_hits[(namespace, qid)] = rows
            # Persist every completed chunk to SQLite immediately so progress survives cancellation/errors.
            cache_obj.put_many(uniprot_provider_key, namespace, chunk_dict)
            emit(
                stage_label,
                sub_offset + len(cached) + done,
                denom,
                f"UniProtKB ({namespace}): {done:,}/{len(missing):,} IDs saved...",
            )

        def _on_status(done_est: float, _tot: int, msg: str) -> None:
            emit(stage_label, sub_offset + len(cached) + done_est, denom, msg)

        uniprot.map_to_uniprotkb(
            namespace,
            missing,
            fields=uniprot_fields,
            job=job,
            on_chunk_result=_on_chunk_result,
            on_status=_on_status,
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

            def _on_md5_batch(batch_dict: dict[str, dict[str, Any] | None], done: int, tot: int) -> None:
                nonlocal network_queries
                network_queries += len(batch_dict)
                uniparc_hits.update(batch_dict)
                cache_obj.put_many("uniparc_md5", NS_UNIPARC_MD5, batch_dict)
                emit(
                    "uniparc_md5",
                    len(cached_up) + done,
                    len(unique_md5s),
                    f"UniParc sequence MD5: {done:,}/{tot:,}...",
                )

            uniparc.lookup_md5s(missing_md5s, job=job, on_batch_result=_on_md5_batch)

        # Fetch full UniProtKB entries for every active accession linked from UniParc!
        md5_uniprot_acs: list[str] = []
        for entry in uniparc_hits.values():
            if not entry:
                continue
            for ac in entry.get("uniProtKBAccessions") or ():
                if ac:
                    md5_uniprot_acs.append(ac)
        if md5_uniprot_acs:
            _check_cancelled(job)
            _fetch_uniprot_batch(NS_UNIPROT, md5_uniprot_acs, "uniprot_from_md5")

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

        unique_ncbi = list(dict.fromkeys(ncbi_needed))
        if unique_ncbi:
            _check_cancelled(job)
            cached_ncbi = {} if bypass_cache else cache_obj.get_many("ncbi_protein", "protein", unique_ncbi)
            ncbi_hits.update(cached_ncbi)
            cache_hits += len(cached_ncbi)
            missing_ncbi = [a for a in unique_ncbi if a not in cached_ncbi]
            if missing_ncbi:
                emit(
                    "ncbi_fallback",
                    len(cached_ncbi),
                    len(unique_ncbi),
                    f"Querying NCBI E-utilities ({len(missing_ncbi):,} IDs)...",
                )
                try:
                    def _on_ncbi_batch(batch_dict: dict[str, dict[str, Any] | None], done: int, tot: int) -> None:
                        nonlocal network_queries
                        network_queries += len(batch_dict)
                        ncbi_hits.update(batch_dict)
                        cache_obj.put_many("ncbi_protein", "protein", batch_dict)
                        emit(
                            "ncbi_fallback",
                            len(cached_ncbi) + done,
                            len(unique_ncbi),
                            f"NCBI protein fallback: {done:,}/{tot:,}...",
                        )

                    ncbi.lookup_proteins(missing_ncbi, job=job, on_batch_result=_on_ncbi_batch)
                except JobCancelled:
                    raise
                except Exception as error:
                    warnings.append(f"NCBI fallback failed: {error}")

            # Fetch NCBI taxonomy ranks for any unique taxids discovered.
            taxids_needed = list(dict.fromkeys(
                str(entry.get("taxid") or "").strip()
                for entry in ncbi_hits.values()
                if entry and str(entry.get("taxid") or "").strip().isdigit() and int(str(entry.get("taxid"))) > 0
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
                        "ncbi_taxonomy",
                        len(cached_tax),
                        len(taxids_needed),
                        f"Querying NCBI Taxonomy ({len(missing_tax):,} taxa)...",
                    )
                    try:
                        def _on_tax_batch(batch_dict: dict[str, list[tuple[str, str]]], done: int, tot: int) -> None:
                            nonlocal network_queries
                            network_queries += len(batch_dict)
                            ncbi_tax_hits.update(batch_dict)
                            cache_obj.put_many("ncbi_taxonomy", "taxonomy", batch_dict)
                            emit(
                                "ncbi_taxonomy",
                                len(cached_tax) + done,
                                len(taxids_needed),
                                f"NCBI Taxonomy: {done:,}/{tot:,} taxa...",
                            )

                        ncbi.lookup_taxonomy(missing_tax, job=job, on_batch_result=_on_tax_batch)
                    except JobCancelled:
                        raise
                    except Exception as error:
                        warnings.append(f"NCBI taxonomy lookup failed: {error}")

    # --- Resolve winning raw record per node before optional UniRef enrichment ---
    # Each tuple: (kind, raw_record, match_method, hit_count, via_md5)
    preliminary: dict[int, tuple[str, Any, str, int, bool]] = {}
    resolved_uniprot_acs: list[str] = []

    for ident in identities:
        node_idx = ident.node_idx
        chosen: tuple[str, Any, str, int, bool] | None = None

        # 1. Primary UniProtKB match
        if ident.db_namespace in UNIPROT_DIRECT_NAMESPACES:
            cands = uniprot_hits.get((ident.db_namespace, ident.query_id)) or []
            best = select_best_uniprot_record(cands)
            if best is not None:
                chosen = (
                    "uniprot",
                    best,
                    _method_tag_for_namespace(ident.db_namespace),
                    len(cands),
                    False,
                )

        # 2. Primary or fallback MD5 match via UniParc
        md5_key = ident.query_id if ident.db_namespace == NS_UNIPARC_MD5 else ident.fallback_md5
        if chosen is None and md5_key:
            up_entry = uniparc_hits.get(md5_key)
            if up_entry is not None:
                ac_cands: list[dict[str, Any]] = []
                for ac in up_entry.get("uniProtKBAccessions") or ():
                    ac_cands.extend(uniprot_hits.get((NS_UNIPROT, ac)) or [])
                best = select_best_uniprot_record(ac_cands)
                if best is not None:
                    chosen = ("uniprot", best, "uniparc_md5", len(ac_cands), True)
                else:
                    chosen = ("uniparc_only", up_entry, "uniparc_md5_only", 1, True)

        # 3. Header fallback for sequence_first misses
        if chosen is None and ident.fallback_header_namespace in UNIPROT_DIRECT_NAMESPACES and ident.fallback_header_id:
            cands = uniprot_hits.get((ident.fallback_header_namespace, ident.fallback_header_id)) or []
            best = select_best_uniprot_record(cands)
            if best is not None:
                chosen = (
                    "uniprot",
                    best,
                    _method_tag_for_namespace(ident.fallback_header_namespace),
                    len(cands),
                    False,
                )

        # 4. NCBI fallback
        if chosen is None and use_ncbi_fallback:
            ncbi_key = None
            if ident.db_namespace in NCBI_FALLBACK_NAMESPACES and ident.query_id:
                ncbi_key = ident.query_id
            elif ident.fallback_header_namespace in NCBI_FALLBACK_NAMESPACES and ident.fallback_header_id:
                ncbi_key = ident.fallback_header_id
            if ncbi_key and ncbi_hits.get(ncbi_key) is not None:
                chosen = ("ncbi", ncbi_hits[ncbi_key], "ncbi_esummary", 1, False)

        if chosen is not None:
            preliminary[node_idx] = chosen
            if chosen[0] == "uniprot":
                ac = str(chosen[1].get("Entry") or "").strip()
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
                try:
                    def _on_ur_chunk(
                        chunk_dict: dict[str, str],
                        done: int,
                        tot: int,
                        _lv=level,
                        _pk=prov_key,
                        _tm=target_map,
                        _c=len(cached_ur),
                    ) -> None:
                        nonlocal network_queries
                        network_queries += len(chunk_dict)
                        _tm.update(chunk_dict)
                        cache_obj.put_many(_pk, NS_UNIPROT, chunk_dict)
                        emit(_pk, _c + done, len(unique_acs), f"{_lv} clusters: {done:,}/{tot:,}...")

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
                        job=job,
                        on_chunk_result=_on_ur_chunk,
                        on_status=_on_ur_status,
                    )
                except JobCancelled:
                    raise
                except Exception as error:
                    warnings.append(f"{level} cluster lookup failed: {error}")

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
            }
            continue
        kind, raw_rec, method, hit_count, via_md5 = item
        if kind == "uniprot":
            ac = str(raw_rec.get("Entry") or "").strip()
            norm = normalize_uniprot_record(
                raw_rec,
                uniref90=uniref90_map.get(ac, ""),
                uniref50=uniref50_map.get(ac, ""),
            )
        elif kind == "uniparc_only":
            norm = normalize_uniparc_only_record(raw_rec)
        else:
            tid = str(raw_rec.get("taxid") or "").strip()
            norm = normalize_ncbi_record(raw_rec, lineage_pairs=ncbi_tax_hits.get(tid))
        method_counts[method] += 1
        node_matches[node_idx] = {
            "record": norm,
            "match_method": method,
            "hit_count": hit_count,
            "matched_via_md5": via_md5,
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
