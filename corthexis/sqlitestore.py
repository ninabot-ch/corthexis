"""CortHeXis memory store — one SQLite file + numpy (zero-config mode).

Same public surface and semantics as the Postgres store (``corthexis.store.Store``) for
everything the indexer, the recall, the MCP server and the dashboard call; selected by
``CORTHEXIS_DATABASE_URL=sqlite:////abs/path/index.db`` through ``storebase.open_store``.

What differs, by design:

* no HNSW: the dense search is an exact brute-force scan (numpy) over the chunks of the
  searched generation, kept in memory and reloaded when the database changes. Postgres
  also scans exactly below ``exact_max_chunks`` (20 000 chunks), so on such a corpus both
  stores rank the same notes; above it Postgres probes HNSW, SQLite keeps scanning
  (~50 000 chunks remain a few tens of ms);
* lexical candidates: every note is scored (the "pick" filter of Postgres only exists to
  bound its GIN probe on large corpora);
* one writer at a time (SQLite WAL: readers never block, a write waits for the previous
  one). Meant for one user and a few thousand notes; a team or a large memory wants
  Postgres;
* the bench (``corthexis.eval``) and the profile switches (``corthexis.switch.Switcher``)
  keep their tables in Postgres only.

Embeddings are stored unit-normalised as float16 BLOBs (what pgvector's ``halfvec`` keeps),
so both stores compute the same cosines. Dependencies: stdlib ``sqlite3`` + ``numpy``.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import levels as _lv
from . import scope as _scope
from . import search as rk
from .contract import DATE_SOURCES, DEFAULT_PROJECT, ChunkRecord, NoteRecord, SeenRecord
from .search import Candidate, Hit, Reranker
from .storebase import (DimensionMismatch, Generation, ProjectView, SearchConfig, StoreError,
                        _iso, _to_dt, sqlite_path)

__all__ = ["SQLiteStore", "PostgresOnly"]


class PostgresOnly(StoreError, AttributeError):
    """A feature that keeps its tables in Postgres (the recall bench, profile switches).
    Also an AttributeError: ``hasattr(store, "pool")`` is False on SQLite."""

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    applied_at  TEXT NOT NULL
);
-- bumped by every write that changes what a search reads (cache invalidation, also across
-- processes: the indexer may run apart from the service)
CREATE TABLE IF NOT EXISTS store_meta (
    key    TEXT PRIMARY KEY,
    value  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS index_generations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    embed_identity  TEXT NOT NULL,
    dim             INTEGER NOT NULL CHECK (dim BETWEEN 1 AND 4000),
    status          TEXT NOT NULL DEFAULT 'building'
                    CHECK (status IN ('building', 'active', 'retired')),
    created_at      TEXT NOT NULL,
    activated_at    TEXT,
    retired_at      TEXT,
    chunk_count     INTEGER NOT NULL DEFAULT 0,
    hnsw_m          INTEGER NOT NULL DEFAULT 16,
    hnsw_ef_construction INTEGER NOT NULL DEFAULT 64,
    index_built     INTEGER NOT NULL DEFAULT 0,
    lexical_weight  REAL CHECK (lexical_weight BETWEEN 0 AND 1)
);
CREATE UNIQUE INDEX IF NOT EXISTS index_generations_one_active
    ON index_generations (status) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS notes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    project         TEXT NOT NULL DEFAULT 'default',
    name            TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    type            TEXT,
    priority        INTEGER NOT NULL DEFAULT 0,
    source_path     TEXT,
    modified        TEXT,
    modified_source TEXT,
    body            TEXT NOT NULL DEFAULT '',
    head_tokens     TEXT NOT NULL DEFAULT '',     -- space-joined folded keywords
    lex_tokens      TEXT NOT NULL DEFAULT '',
    level           INTEGER NOT NULL DEFAULT 2,
    updated_at      TEXT NOT NULL,
    UNIQUE (project, name)
);
CREATE INDEX IF NOT EXISTS notes_name ON notes (name);
CREATE INDEX IF NOT EXISTS notes_source_path ON notes (source_path);

CREATE TABLE IF NOT EXISTS lex_df (
    token   TEXT PRIMARY KEY,
    df      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS note_versions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project       TEXT NOT NULL DEFAULT 'default',
    note_name     TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    first_seen    TEXT NOT NULL,
    seeded        INTEGER NOT NULL DEFAULT 0,
    date_source   TEXT NOT NULL DEFAULT 'indexed',
    description   TEXT NOT NULL DEFAULT '',
    body          TEXT NOT NULL DEFAULT '',
    seen_at       TEXT NOT NULL DEFAULT '',
    last_seen     TEXT NOT NULL,
    extra         TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS note_versions_project_name
    ON note_versions (project, note_name, id);
CREATE INDEX IF NOT EXISTS note_versions_hash ON note_versions (content_hash);

-- embedding = unit vector as float16 little-endian bytes; toks = the chunk's folded keywords
CREATE TABLE IF NOT EXISTS chunks (
    generation_id  INTEGER NOT NULL REFERENCES index_generations(id),
    note_id        INTEGER NOT NULL,
    idx            INTEGER NOT NULL,
    body           TEXT NOT NULL,
    embedding      BLOB NOT NULL,
    toks           TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (generation_id, note_id, idx)
);
CREATE INDEX IF NOT EXISTS chunks_note ON chunks (note_id);

CREATE TABLE IF NOT EXISTS links (
    project  TEXT NOT NULL DEFAULT 'default',
    src      TEXT NOT NULL,
    dst      TEXT NOT NULL,
    PRIMARY KEY (project, src, dst)
);
CREATE INDEX IF NOT EXISTS links_project_dst ON links (project, dst);

CREATE TABLE IF NOT EXISTS recall_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    at             TEXT NOT NULL,
    channel        TEXT NOT NULL,
    session_id     TEXT,
    agent_id       TEXT,
    query          TEXT,
    note_name      TEXT NOT NULL,
    rank           INTEGER,
    score          REAL,
    rerank         REAL,
    content_hash   TEXT,
    generation_id  INTEGER,
    project        TEXT,
    level          INTEGER
);
CREATE INDEX IF NOT EXISTS recall_log_session ON recall_log (session_id, at);
CREATE INDEX IF NOT EXISTS recall_log_note ON recall_log (note_name, at);

CREATE TABLE IF NOT EXISTS recall_turns (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    at             TEXT NOT NULL,
    channel        TEXT NOT NULL,
    session_id     TEXT,
    agent_id       TEXT,
    query          TEXT,
    candidates     INTEGER NOT NULL DEFAULT 0,
    injected       INTEGER NOT NULL DEFAULT 0,
    deduplicated   INTEGER NOT NULL DEFAULT 0,
    skipped        TEXT,
    degraded       INTEGER NOT NULL DEFAULT 0,
    reranked       INTEGER NOT NULL DEFAULT 0,
    latency_ms     INTEGER,
    threshold      REAL,
    profile        TEXT,
    generation_id  INTEGER
);
CREATE INDEX IF NOT EXISTS recall_turns_at ON recall_turns (at);

CREATE TABLE IF NOT EXISTS note_level_floor (
    project TEXT NOT NULL,
    name TEXT NOT NULL,
    level INTEGER NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    set_by TEXT NOT NULL DEFAULT '',
    set_at TEXT NOT NULL,
    PRIMARY KEY (project, name)
);

CREATE TABLE IF NOT EXISTS note_access (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    via TEXT NOT NULL,
    actor TEXT,
    session_id TEXT,
    project TEXT NOT NULL,
    note_name TEXT NOT NULL,
    level INTEGER NOT NULL DEFAULT 2,
    query TEXT
);
CREATE INDEX IF NOT EXISTS note_access_session ON note_access (session_id);

CREATE TABLE IF NOT EXISTS generation_profiles (
    generation_id  INTEGER PRIMARY KEY,
    profile        TEXT NOT NULL,
    target         TEXT NOT NULL DEFAULT '{}',
    updated_at     TEXT NOT NULL
);
"""


def _now() -> str:
    """UTC timestamps with a fixed width, so that text order = time order."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds")


def _ts(d: datetime.datetime) -> str:
    if d.tzinfo is None:
        d = d.replace(tzinfo=datetime.timezone.utc)
    return d.astimezone(datetime.timezone.utc).isoformat(timespec="microseconds")


def _unit16(vec: Sequence[float], dim: int) -> np.ndarray:
    """Unit vector rounded to half precision (= pgvector halfvec), as float16."""
    a = np.asarray(vec, dtype=np.float32)
    if a.ndim != 1 or a.shape[0] != dim:
        raise DimensionMismatch(f"vector of dimension {a.shape[-1] if a.ndim else 0}, "
                                f"generation expects {dim}")
    n = float(np.linalg.norm(a))
    if n > 0:
        a = a / n
    return a.astype(np.float16)


def _blob(v16: np.ndarray) -> bytes:
    return v16.astype("<f2").tobytes()


def _unblob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<f2")


def _toks(s: str | None) -> list[str]:
    return s.split() if s else []


def _scope_sql(scope: tuple[str, ...], project: str = "project", level: str = "level"
               ) -> tuple[str, list]:
    """SQL condition keeping the rows of the scope's projects whose level is within the
    clearance of that project (``project`` / ``level`` = the column expressions)."""
    ps, cs = _scope.sql_args(scope)
    if not ps:
        return "0", []
    parts, args = [], []
    for p, c in zip(ps, cs):
        parts.append(f"({project} = ? AND {level} <= ?)")
        args += [p, int(c)]
    return "(" + " OR ".join(parts) + ")", args


def _like_re(pattern: str) -> re.Pattern:
    """A Postgres LIKE pattern as a regex (``%`` any run, ``_`` one character)."""
    out = []
    for ch in pattern:
        out.append(".*" if ch == "%" else "." if ch == "_" else re.escape(ch))
    return re.compile("".join(out) + r"\Z", re.S)


def _percentile(values: list[float], q: float) -> float | None:
    """Postgres percentile_cont (linear interpolation)."""
    vs = sorted(v for v in values if v is not None)
    if not vs:
        return None
    pos = q * (len(vs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(vs) - 1)
    return float(vs[lo] + (vs[hi] - vs[lo]) * (pos - lo))


_GEN_COLS = ("id, embed_identity, dim, created_at, status, activated_at, retired_at, "
             "chunk_count, hnsw_m, hnsw_ef_construction, index_built, lexical_weight")


def _gen(row) -> Generation | None:
    if not row:
        return None
    d = dict(row)
    d["index_built"] = bool(d["index_built"])
    return Generation(**d)


_SEEN_COLS = ("note_name AS name, content_hash, first_seen, seeded, date_source, description, "
              "body, seen_at, extra")


def _seen(row) -> SeenRecord | None:
    if not row:
        return None
    d = dict(row)
    d["seeded"] = bool(d["seeded"])
    d["extra"] = json.loads(d["extra"] or "{}")
    return SeenRecord(**d)


class _GenCache:
    """Everything a search of one generation reads, in memory (rebuilt on change)."""

    def __init__(self, version: int, gen_id: int):
        self.version = version
        self.gen_id = gen_id
        # notes (all notes of the store, position = index in these lists)
        self.ids: list[int] = []
        self.pos: dict[int, int] = {}
        self.meta: list[tuple] = []          # (name, description, priority, modified,
        #                                     modified_source, source_path, project, level)
        self.head_idx: dict[str, list[int]] = {}
        self.lex_idx: dict[str, list[int]] = {}
        self.df: dict[str, int] = {}
        self.n_notes = 0
        # chunks of the generation, sorted by (note position, idx)
        self.c_pos = np.zeros(0, dtype=np.int64)
        self.c_idx = np.zeros(0, dtype=np.int64)
        self.c_body: list[str] = []
        self.c_toks: list[frozenset[str]] = []
        self.mat = np.zeros((0, 1), dtype=np.float32)


class SQLiteStore:
    """See the module docstring. Thread-safe (one connection, one lock); several processes
    may open the same file (WAL)."""

    backend = "sqlite"
    ACTIVE_TTL = 2.0

    def __init__(self, dsn: str | None = None, *, migrate: bool = True,
                 config: SearchConfig | None = None, connect_timeout: float = 10.0,
                 path: str | os.PathLike | None = None, **_pool_knobs):
        from .config import env

        self.dsn = dsn or env("DATABASE_URL") or ""
        if path is None:
            if not self.dsn:
                raise StoreError("no database: pass a DSN or set CORTHEXIS_DATABASE_URL")
            path = sqlite_path(self.dsn)
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.config = config or SearchConfig.from_env()
        self._lock = threading.RLock()
        self._con = sqlite3.connect(self.path, timeout=max(float(connect_timeout), 5.0),
                                    isolation_level=None, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA busy_timeout = 10000")
        if self.path != ":memory:":
            self._con.execute("PRAGMA journal_mode = WAL")
        self._con.execute("PRAGMA synchronous = NORMAL")
        self._cache: _GenCache | None = None
        self._closed = False
        if migrate:
            self.migrate()

    # ------------------------------------------------------------------ plumbing
    @property
    def pool(self):
        raise PostgresOnly("this feature needs the Postgres store (the recall bench and the "
                           "profile switches keep their tables there); the SQLite store "
                           "serves search, recall, indexing and review")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._cache = None
                self._con.close()

    def __enter__(self) -> "SQLiteStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _q(self, sql: str, args: Sequence = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._con.execute(sql, args).fetchall()

    def _q1(self, sql: str, args: Sequence = ()):
        with self._lock:
            return self._con.execute(sql, args).fetchone()

    @contextlib.contextmanager
    def _tx(self, bump: bool = False):
        """One write transaction (BEGIN IMMEDIATE: one writer at a time across processes).
        ``bump`` = this write changes what a search reads."""
        with self._lock:
            con = self._con
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
                if bump:
                    con.execute("INSERT INTO store_meta(key, value) VALUES ('version', 1) "
                                "ON CONFLICT(key) DO UPDATE SET value = value + 1")
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
            if bump:
                self._cache = None

    def _version(self) -> int:
        r = self._q1("SELECT value FROM store_meta WHERE key = 'version'")
        return int(r[0]) if r else 0

    # ------------------------------------------------------------------ migrations
    @staticmethod
    def migrations() -> list[tuple[int, str, str]]:
        return [(SCHEMA_VERSION, "init", _SCHEMA)]

    def migrate(self) -> list[int]:
        applied = []
        with self._lock:
            for version, name, sql in self.migrations():
                self._con.execute("BEGIN IMMEDIATE")
                try:
                    exists = self._con.execute(
                        "SELECT 1 FROM sqlite_master WHERE name = 'schema_migrations'"
                    ).fetchone()
                    if exists and self._con.execute(
                            "SELECT 1 FROM schema_migrations WHERE version = ?",
                            (version,)).fetchone():
                        self._con.execute("COMMIT")
                        continue
                    for stmt in _split_sql(sql):
                        self._con.execute(stmt)
                    self._con.execute("INSERT INTO schema_migrations(version, name, applied_at)"
                                      " VALUES (?, ?, ?)", (version, name, _now()))
                    self._con.execute("COMMIT")
                except BaseException:
                    self._con.execute("ROLLBACK")
                    raise
                applied.append(version)
        return applied

    def schema_version(self) -> int:
        return int(self._q1("SELECT max(version) FROM schema_migrations")[0])

    # ------------------------------------------------------------------ generations
    def create_generation(self, embed_identity: str, dim: int, *, hnsw_m: int = 16,
                          hnsw_ef_construction: int = 64, build_index: bool = False,
                          lexical_weight: float | None = None) -> Generation:
        if not 1 <= int(dim) <= 4000:
            raise StoreError(f"dimension {dim} out of range (1..4000 for halfvec HNSW)")
        with self._tx() as con:
            cur = con.execute(
                "INSERT INTO index_generations(embed_identity, dim, hnsw_m, hnsw_ef_construction,"
                " lexical_weight, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (embed_identity, int(dim), int(hnsw_m), int(hnsw_ef_construction),
                 lexical_weight, _now()))
            gid = cur.lastrowid
        if build_index:
            self.build_index(gid)
        return self.get_generation(gid)

    def build_index(self, generation: int | Generation, *,
                    maintenance_work_mem: str | None = None) -> None:
        """No index to build (exact scan); only flags the generation as ready."""
        g = self._require_gen(generation)
        if g.index_built:
            return
        with self._tx() as con:
            con.execute("UPDATE index_generations SET index_built = 1 WHERE id = ?", (g.id,))

    def activate_generation(self, generation: int | Generation) -> Generation:
        g = self._require_gen(generation)
        if g.status == "active":
            return g
        self.build_index(g.id)
        now = _now()
        with self._tx(bump=True) as con:
            con.execute("UPDATE index_generations SET status = 'retired', retired_at = ? "
                        "WHERE status = 'active'", (now,))
            con.execute("UPDATE index_generations SET status = 'active', activated_at = ?, "
                        "retired_at = NULL WHERE id = ?", (now, g.id))
        return self.get_generation(g.id)

    def set_lexical_weight(self, generation: int | Generation, weight: float | None) -> None:
        g = self._require_gen(generation)
        with self._tx(bump=True) as con:
            con.execute("UPDATE index_generations SET lexical_weight = ? WHERE id = ?",
                        (weight, g.id))

    def retire_generation(self, generation: int | Generation) -> None:
        g = self._require_gen(generation)
        with self._tx(bump=True) as con:
            con.execute("UPDATE index_generations SET status = 'retired', retired_at = ? "
                        "WHERE id = ?", (_now(), g.id))

    def drop_generation(self, generation: int | Generation) -> None:
        g = self._require_gen(generation)
        if g.status == "active":
            raise StoreError("refusing to drop the active generation; activate another first")
        with self._tx(bump=True) as con:
            con.execute("DELETE FROM chunks WHERE generation_id = ?", (g.id,))
            con.execute("DELETE FROM generation_profiles WHERE generation_id = ?", (g.id,))
            con.execute("DELETE FROM index_generations WHERE id = ?", (g.id,))
            for r in con.execute("SELECT id FROM notes n WHERE NOT EXISTS "
                                 "(SELECT 1 FROM chunks c WHERE c.note_id = n.id)").fetchall():
                self._delete_note_row(con, r[0])

    def purge_retired(self, older_than: datetime.timedelta = datetime.timedelta(days=7)
                      ) -> list[int]:
        cutoff = datetime.datetime.now(datetime.timezone.utc) - older_than
        ids = [r["id"] for r in self._q(
            "SELECT id, retired_at FROM index_generations WHERE status = 'retired' ORDER BY id")
            if (_to_dt(r["retired_at"]) or cutoff) < cutoff]
        for i in ids:
            self.drop_generation(i)
        return ids

    def active_generation(self) -> Generation | None:
        return _gen(self._q1(f"SELECT {_GEN_COLS} FROM index_generations "
                             "WHERE status = 'active'"))

    def get_generation(self, gen_id: int) -> Generation | None:
        return _gen(self._q1(f"SELECT {_GEN_COLS} FROM index_generations WHERE id = ?",
                             (int(gen_id),)))

    def list_generations(self) -> list[Generation]:
        return [_gen(r) for r in self._q(f"SELECT {_GEN_COLS} FROM index_generations "
                                         "ORDER BY id")]

    def generations(self) -> list[Generation]:
        return self.list_generations()

    def _require_gen(self, generation: int | Generation | None) -> Generation:
        if generation is None:
            g = self.active_generation()
            if g is None:
                raise StoreError("no active index generation")
            return g
        gid = generation.id if isinstance(generation, Generation) else int(generation)
        g = self.get_generation(gid)
        if g is None:
            raise StoreError(f"unknown index generation {gid}")
        return g

    # how each generation is served (corthexis.switch: record_target / target_of)
    def generation_target(self, generation: int) -> dict | None:
        r = self._q1("SELECT target FROM generation_profiles WHERE generation_id = ?",
                     (int(generation),))
        return json.loads(r[0]) if r else None

    def record_generation_target(self, generation: int, profile: str, target: dict) -> None:
        with self._tx() as con:
            con.execute(
                "INSERT INTO generation_profiles(generation_id, profile, target, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(generation_id) DO UPDATE SET "
                "profile = excluded.profile, target = excluded.target, "
                "updated_at = excluded.updated_at",
                (int(generation), profile, json.dumps(target), _now()))

    # ------------------------------------------------------------------ notes
    def upsert_note(self, note: NoteRecord, chunks: list[ChunkRecord] | None,
                    generation: int | Generation) -> None:
        if chunks is None:
            self._upsert_meta(note, generation)
        else:
            self.upsert_notes([(note, chunks)], generation)

    def upsert_notes(self, items: Iterable[tuple[NoteRecord, list[ChunkRecord]]],
                     generation: int | Generation) -> int:
        g = self._require_gen(generation)
        items = list(items)
        if not items:
            return 0
        prepared = []
        for note, chunks in items:
            vecs = [_blob(_unit16(c.embedding, g.dim)) for c in chunks]  # validate first
            prepared.append((note, chunks, vecs, [sorted(rk.tokens(c.body)) for c in chunks]))
        written = 0
        with self._tx(bump=True) as con:
            ids = self._write_notes(con, [(p[0], p[3]) for p in prepared])
            removed = 0
            for nid in ids.values():
                removed += con.execute("DELETE FROM chunks WHERE generation_id = ? AND "
                                       "note_id = ?", (g.id, nid)).rowcount
            rows = []
            for note, chunks, vecs, toks in prepared:
                nid = ids[(_scope.project_of(note), note.name)]
                for c, v, tk in zip(chunks, vecs, toks):
                    rows.append((g.id, nid, int(c.idx), c.body, v, " ".join(tk)))
            con.executemany("INSERT OR REPLACE INTO chunks(generation_id, note_id, idx, body,"
                            " embedding, toks) VALUES (?,?,?,?,?,?)", rows)
            written = len(rows)
            con.execute("UPDATE index_generations SET chunk_count = chunk_count + ? "
                        "WHERE id = ?", (written - removed, g.id))
        return written

    def _upsert_meta(self, note: NoteRecord, generation: int | Generation) -> None:
        g = self._require_gen(generation)
        with self._tx(bump=True) as con:
            toks = [_toks(r[0]) for r in con.execute(
                "SELECT c.toks FROM chunks c JOIN notes n ON n.id = c.note_id "
                "WHERE c.generation_id = ? AND n.name = ? AND n.project = ? ORDER BY c.idx",
                (g.id, note.name, _scope.project_of(note))).fetchall()]
            self._write_notes(con, [(note, toks)])

    def _write_notes(self, con, items: list[tuple[NoteRecord, list[list[str]]]]
                     ) -> dict[tuple[str, str], int]:
        """Upsert the notes rows and keep lex_df in step (same rules as Store)."""
        delta: dict[str, int] = {}
        ids: dict[tuple[str, str], int] = {}
        now = _now()
        for note, chunk_toks in items:
            project = _scope.project_of(note)
            key = (project, note.name)
            head = sorted(rk.head_tokens(note.name, note.description))
            lex = set(rk.tokens(f"{note.name} {note.description or ''}"))
            if chunk_toks:
                for tk in chunk_toks:
                    lex.update(tk)
            else:
                lex |= rk.tokens(note.body or "")
            old = con.execute("SELECT id, lex_tokens, level FROM notes WHERE project = ? "
                              "AND name = ?", key).fetchone()
            prev = set(_toks(old["lex_tokens"])) if old else None
            for t in lex - (prev or set()):
                delta[t] = delta.get(t, 0) + 1
            for t in (prev or set()) - lex:
                delta[t] = delta.get(t, 0) - 1
            if prev is None:
                delta[""] = delta.get("", 0) + 1
            floor = con.execute("SELECT level FROM note_level_floor WHERE project = ? AND "
                                "name = ?", key).fetchone()
            level = max(_lv.of(note), int(floor[0]) if floor else 0)
            vals = (note.description or "", note.type, int(note.priority or 0),
                    note.source_path, _iso(note.modified), note.modified_source,
                    note.body or "", " ".join(head), " ".join(sorted(lex)))
            if old is None:
                cur = con.execute(
                    "INSERT INTO notes(description, type, priority, source_path, modified,"
                    " modified_source, body, head_tokens, lex_tokens, project, name, level,"
                    " updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (*vals, project, note.name, level, now))
                ids[key] = cur.lastrowid
            else:
                # an upsert never LOWERS a level (only set_level does)
                con.execute(
                    "UPDATE notes SET description = ?, type = ?, priority = ?, source_path = ?,"
                    " modified = ?, modified_source = ?, body = ?, head_tokens = ?,"
                    " lex_tokens = ?, level = ?, updated_at = ? WHERE id = ?",
                    (*vals, max(level, int(old["level"])), now, old["id"]))
                ids[key] = old["id"]
        self._apply_df(con, delta)
        return ids

    @staticmethod
    def _apply_df(con, delta: dict[str, int]) -> None:
        delta = {t: d for t, d in delta.items() if d}
        if not delta:
            return
        con.executemany("INSERT INTO lex_df(token, df) VALUES (?, ?) ON CONFLICT(token) "
                        "DO UPDATE SET df = df + excluded.df", sorted(delta.items()))
        neg = [(t,) for t, d in delta.items() if d < 0]
        if neg:
            con.executemany("DELETE FROM lex_df WHERE token = ? AND df <= 0", neg)

    def lex_df(self) -> dict[str, int]:
        """Document frequency of every folded keyword ('' = number of notes)."""
        return {r[0]: int(r[1]) for r in self._q("SELECT token, df FROM lex_df")}

    def delete_note(self, name: str, generation: int | Generation | None = None, *,
                    project: str = DEFAULT_PROJECT) -> None:
        gens = [self._require_gen(generation)] if generation is not None \
            else self.list_generations()
        with self._tx(bump=True) as con:
            row = con.execute("SELECT id FROM notes WHERE name = ? AND project = ?",
                              (name, project)).fetchone()
            if row is None:
                return
            for g in gens:
                n = con.execute("DELETE FROM chunks WHERE generation_id = ? AND note_id = ?",
                                (g.id, row[0])).rowcount
                if n:
                    con.execute("UPDATE index_generations SET chunk_count = chunk_count - ? "
                                "WHERE id = ?", (n, g.id))
            if not con.execute("SELECT 1 FROM chunks WHERE note_id = ? LIMIT 1",
                               (row[0],)).fetchone():
                self._delete_note_row(con, row[0])

    def _delete_note_row(self, con, note_id: int) -> None:
        r = con.execute("SELECT name, project, lex_tokens FROM notes WHERE id = ?",
                        (note_id,)).fetchone()
        if r is None:
            return
        con.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        delta = {t: -1 for t in _toks(r["lex_tokens"])}
        delta[""] = -1
        self._apply_df(con, delta)
        con.execute("DELETE FROM links WHERE src = ? AND project = ?", (r["name"], r["project"]))

    _NOTE_COLS = ("name, description, type, priority, source_path, modified, "
                  "modified_source, body, project, level")

    def get_note(self, name: str, project: str = DEFAULT_PROJECT) -> NoteRecord | None:
        r = self._q1(f"SELECT {self._NOTE_COLS} FROM notes WHERE name = ? AND project = ?",
                     (name, project))
        return NoteRecord(**dict(r)) if r else None

    def resolve_note(self, name: str, projects: Iterable[str] | None = None
                     ) -> NoteRecord | None:
        scope = _scope.normalize(projects)
        if scope == ():
            return None
        sql, args = f"SELECT {self._NOTE_COLS} FROM notes WHERE name = ?", [name]
        if scope is not None:
            cond, cargs = _scope_sql(scope)
            sql, args = sql + " AND " + cond, args + cargs
        sql += " ORDER BY (project = 'shared'), (project <> ?), project LIMIT 1"
        r = self._q1(sql, [*args, DEFAULT_PROJECT])
        return NoteRecord(**dict(r)) if r else None

    def for_project(self, project: str) -> ProjectView:
        return ProjectView(self, project)

    def find_note_by_path(self, stem: str, projects: Iterable[str] | None = None) -> str | None:
        stem = stem.removesuffix(".md")
        scope = _scope.normalize(projects)
        if scope == ():
            return None
        sql, args = "SELECT name, source_path, project FROM notes", []
        if scope is not None:
            cond, args = _scope_sql(scope)
            sql += " WHERE " + cond
        rows = self._q(sql + " ORDER BY (project = 'shared'), id", args)
        for like in (f"%/{stem}.md", f"%/{stem.replace('-', '_')}.md"):
            rx = _like_re(like)        # same LIKE semantics as Postgres (case-sensitive)
            for r in rows:
                if r["source_path"] and rx.match(r["source_path"]):
                    return r["name"]
        return None

    def get_chunks(self, name: str, generation: int | Generation | None = None, *,
                   project: str = DEFAULT_PROJECT) -> list[ChunkRecord]:
        g = self._require_gen(generation)
        return [ChunkRecord(r["idx"], r["body"],
                            _unblob(r["embedding"]).astype(np.float32).tolist())
                for r in self._q(
                    "SELECT c.idx, c.body, c.embedding FROM chunks c JOIN notes n "
                    "ON n.id = c.note_id WHERE c.generation_id = ? AND n.name = ? AND "
                    "n.project = ? ORDER BY c.idx", (g.id, name, project))]

    def note_names(self, generation: int | Generation | None = None, *,
                   project: str | None = None) -> set[str]:
        where, args = ("WHERE n.project = ?", [project]) if project is not None else ("", [])
        if generation is None:
            return {r[0] for r in self._q(f"SELECT name FROM notes n {where}", args)}
        g = self._require_gen(generation)
        cond = f"{where} AND" if where else "WHERE"
        return {r[0] for r in self._q(
            f"SELECT n.name FROM notes n {cond} EXISTS (SELECT 1 FROM chunks c WHERE "
            "c.generation_id = ? AND c.note_id = n.id)", [*args, g.id])}

    # ------------------------------------------------------------------ dates (truth)
    def note_seen(self, name: str, project: str = DEFAULT_PROJECT) -> SeenRecord | None:
        return _seen(self._q1(
            f"SELECT {_SEEN_COLS} FROM note_versions WHERE note_name = ? AND project = ?"
            " ORDER BY id DESC LIMIT 1", (name, project)))

    def record_seen(self, rec: SeenRecord, project: str = DEFAULT_PROJECT) -> None:
        if rec.date_source not in DATE_SOURCES:
            raise StoreError(f"unknown date_source {rec.date_source!r} ({', '.join(DATE_SOURCES)})")
        with self._tx() as con:
            last = con.execute(
                "SELECT id, content_hash, description FROM note_versions WHERE note_name = ? "
                "AND project = ? ORDER BY id DESC LIMIT 1", (rec.name, project)).fetchone()
            if last and (last["content_hash"], last["description"]) == (rec.content_hash,
                                                                         rec.description or ""):
                con.execute(
                    "UPDATE note_versions SET first_seen = ?, seeded = ?, date_source = ?, "
                    "body = ?, last_seen = ? WHERE id = ?",
                    (_iso(rec.first_seen), int(bool(rec.seeded)), rec.date_source,
                     rec.body or "", _now(), last["id"]))
                return
            con.execute(
                "INSERT INTO note_versions(note_name, content_hash, first_seen, seeded, "
                "date_source, description, body, seen_at, extra, project, last_seen) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (rec.name, rec.content_hash, _iso(rec.first_seen), int(bool(rec.seeded)),
                 rec.date_source, rec.description or "", rec.body or "",
                 _iso(rec.seen_at) or "", json.dumps(rec.extra or {}), project, _now()))

    def find_seen(self, content_hashes: Sequence[str],
                  project: str = DEFAULT_PROJECT) -> SeenRecord | None:
        hs = list(content_hashes)
        if not hs:
            return None
        rows = self._q(f"SELECT id, {_SEEN_COLS} FROM note_versions WHERE content_hash IN "
                       f"({','.join('?' * len(hs))}) AND project = ?", [*hs, project])
        if not rows:
            return None
        far = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)
        best = min(rows, key=lambda r: (_to_dt(r["first_seen"]) or far, r["id"]))
        d = dict(best)
        d.pop("id")
        return _seen(d)

    def seen_count(self, project: str | None = None) -> int:
        where, args = ("", ()) if project is None else (" WHERE project = ?", (project,))
        return int(self._q1("SELECT count(DISTINCT note_name) FROM note_versions" + where,
                            args)[0])

    def note_versions(self, name: str, limit: int = 20,
                      project: str = DEFAULT_PROJECT) -> list[SeenRecord]:
        rows = self._q(f"SELECT {_SEEN_COLS} FROM note_versions WHERE note_name = ? AND "
                       "project = ? ORDER BY id DESC LIMIT ?", (name, project, int(limit)))
        return [_seen(r) for r in reversed(rows)]

    # ------------------------------------------------------------------ links / recall
    def set_links(self, src: str, dsts: Iterable[str], project: str = DEFAULT_PROJECT) -> None:
        dsts = sorted({d for d in dsts if d and d != src})
        with self._tx() as con:
            con.execute("DELETE FROM links WHERE src = ? AND project = ?", (src, project))
            con.executemany("INSERT INTO links(project, src, dst) VALUES (?, ?, ?)",
                            [(project, src, d) for d in dsts])

    def links(self, name: str, project: str = DEFAULT_PROJECT) -> dict:
        out = []
        for r in self._q("SELECT dst FROM links WHERE src = ? AND project = ? ORDER BY dst",
                         (name, project)):
            n = self._q1("SELECT id, description FROM notes WHERE name = ? AND project IN "
                         "(?, 'shared') ORDER BY (project = 'shared') LIMIT 1",
                         (r["dst"], project))
            out.append({"name": r["dst"], "description": n["description"] if n else "",
                        "exists": n is not None})
        back = [dict(r) for r in self._q(
            "SELECT l.src AS name, n.description FROM links l JOIN notes n "
            "ON n.name = l.src AND n.project = l.project WHERE l.dst = ? AND l.project = ? "
            "ORDER BY l.src", (name, project))]
        return {"note": name, "links": out, "backlinks": back}

    def _hit_level(self, con, h) -> int:
        if getattr(h, "level", None) is not None:
            return _lv.clamp(h.level)
        r = con.execute("SELECT level FROM notes WHERE name = ? AND project = ?",
                        (h.note_name, _scope.project_of(h))).fetchone()
        return int(r[0]) if r else _lv.DEFAULT

    def _insert_access(self, con, via, actor, session_id, query, hits) -> None:
        now = _now()
        con.executemany(
            "INSERT INTO note_access(at, via, actor, session_id, project, note_name, level,"
            " query) VALUES (?,?,?,?,?,?,?,?)",
            [(now, via, actor, session_id, _scope.project_of(h), h.note_name,
              self._hit_level(con, h), (query or "")[:500] or None) for h in hits])

    def log_recall(self, channel: str, hits: Sequence[Hit], *, session_id: str | None = None,
                   agent_id: str | None = None, query: str | None = None) -> int:
        if not hits:
            return 0
        now = _now()
        with self._tx() as con:
            rows = []
            for i, h in enumerate(hits):
                proj = _scope.project_of(h)
                ch = con.execute("SELECT content_hash FROM note_versions WHERE note_name = ? "
                                 "AND project = ? ORDER BY id DESC LIMIT 1",
                                 (h.note_name, proj)).fetchone()
                rows.append((now, channel, session_id, agent_id, query, h.note_name, i + 1,
                             h.score, h.rerank, ch[0] if ch else None, h.generation, proj,
                             self._hit_level(con, h)))
            con.executemany(
                "INSERT INTO recall_log(at, channel, session_id, agent_id, query, note_name,"
                " rank, score, rerank, content_hash, generation_id, project, level)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self._insert_access(con, channel, None, session_id, query, hits)
        return len(hits)

    def log_access(self, via: str, notes: Sequence, *, actor: str | None = None,
                   session_id: str | None = None, query: str | None = None) -> int:
        rows = []
        for n in notes or ():
            name = (n.get("note_name") or n.get("name")) if isinstance(n, dict) else (
                getattr(n, "note_name", None) or getattr(n, "name", None))
            if not name:
                continue
            lvl = n.get("level") if isinstance(n, dict) else getattr(n, "level", None)
            rows.append(Hit(note_name=name, score=0.0, cosine=None, lexical=0.0, rerank=None,
                            snippet="", age_days=None, date_source="",
                            project=_scope.project_of(n),
                            level=_lv.of(n) if lvl is not None else None))
        if not rows:
            return 0
        with self._tx() as con:
            self._insert_access(con, via, actor, session_id, query, rows)
        return len(rows)

    def access_log(self, *, projects: Iterable[str] | None = None, actor: str | None = None,
                   session_id: str | None = None, note: str | None = None,
                   since: datetime.datetime | None = None, limit: int = 500) -> list[dict]:
        where, args = [], []
        if projects is not None:
            ps = sorted(set(projects))
            where.append(f"project IN ({','.join('?' * len(ps))})" if ps else "0")
            args += ps
        for col, v in (("actor", actor), ("session_id", session_id), ("note_name", note)):
            if v:
                where.append(f"{col} = ?")
                args.append(v)
        if since is not None:
            where.append("at >= ?")
            args.append(_ts(since))
        sql = ("SELECT id, at, via, actor, session_id, project, note_name, level, query"
               " FROM note_access" + (" WHERE " + " AND ".join(where) if where else "")
               + " ORDER BY id DESC LIMIT ?")
        return [dict(r) for r in self._q(sql, (*args, max(1, min(int(limit), 100000))))]

    def session_level(self, session_id: str) -> int | None:
        if not session_id:
            return None
        r = self._q1("SELECT max(level) FROM note_access WHERE session_id = ?", (session_id,))
        return None if r is None or r[0] is None else int(r[0])

    def note_level(self, name: str, project: str = DEFAULT_PROJECT) -> int | None:
        r = self._q1("SELECT level FROM notes WHERE name = ? AND project = ?", (name, project))
        return None if r is None else int(r[0])

    def levels(self, project: str) -> dict[str, int]:
        return {r[0]: int(r[1]) for r in self._q("SELECT name, level FROM notes WHERE "
                                                 "project = ?", (project,))}

    def level_floor(self, name: str, project: str = DEFAULT_PROJECT) -> int | None:
        r = self._q1("SELECT level FROM note_level_floor WHERE name = ? AND project = ?",
                     (name, project))
        return None if r is None else int(r[0])

    def set_level(self, name: str, level: int, *, project: str = DEFAULT_PROJECT,
                  by: str = "", reason: str = "") -> None:
        level = _lv.clamp(level)
        with self._tx(bump=True) as con:
            con.execute(
                "INSERT INTO note_level_floor(project, name, level, reason, set_by, set_at)"
                " VALUES (?,?,?,?,?,?) ON CONFLICT(project, name) DO UPDATE SET"
                " level = excluded.level, reason = excluded.reason, set_by = excluded.set_by,"
                " set_at = excluded.set_at",
                (project, name, level, reason[:500], by[:200], _now()))
            con.execute("UPDATE notes SET level = ? WHERE name = ? AND project = ?",
                        (level, name, project))

    def recalled_notes(self, session_id: str, *, agent_id: str | None = None,
                       channels: Sequence[str] = ("prompt", "spawn")) -> set[str]:
        if not session_id:
            return set()
        chans = list(channels)
        if not chans:
            return set()
        return {r[0] for r in self._q(
            "SELECT DISTINCT note_name FROM recall_log WHERE session_id = ? AND agent_id IS ?"
            f" AND channel IN ({','.join('?' * len(chans))})", [session_id, agent_id, *chans])}

    def existing_names(self, names: Iterable[str], *,
                       projects: Iterable[str] | None = None) -> set[str]:
        names = sorted({n for n in names if n})
        scope = _scope.normalize(projects)
        if not names or scope == ():
            return set()
        sql = f"SELECT name FROM notes WHERE name IN ({','.join('?' * len(names))})"
        args = list(names)
        if scope is not None:
            cond, cargs = _scope_sql(scope)
            sql, args = sql + " AND " + cond, args + cargs
        return {r[0] for r in self._q(sql, args)}

    def log_recall_turn(self, channel: str, *, session_id: str | None = None,
                        agent_id: str | None = None, query: str | None = None,
                        candidates: int = 0, injected: int = 0, deduplicated: int = 0,
                        skipped: str | None = None, degraded: bool = False,
                        reranked: bool = False, latency_ms: int | None = None,
                        threshold: float | None = None, profile: str | None = None,
                        generation: int | None = None) -> None:
        with self._tx() as con:
            con.execute(
                "INSERT INTO recall_turns(at, channel, session_id, agent_id, query, candidates,"
                " injected, deduplicated, skipped, degraded, reranked, latency_ms, threshold,"
                " profile, generation_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), channel, session_id, agent_id, (query or "")[:2000] or None,
                 candidates, injected, deduplicated, skipped, int(bool(degraded)),
                 int(bool(reranked)), latency_ms, threshold, profile, generation))

    def recall_log(self, *, session_id: str | None = None, note: str | None = None,
                   limit: int = 200, projects: Iterable[str] | None = None) -> list[dict]:
        where, args = [], []
        scope = _scope.normalize(projects)
        if scope == ():
            return []
        if scope is not None:
            cond, cargs = _scope_sql(scope, "coalesce(project, 'default')",
                                     "coalesce(level, 2)")
            where.append(cond)
            args += cargs
        if session_id:
            where.append("session_id = ?")
            args.append(session_id)
        if note:
            where.append("note_name = ?")
            args.append(note)
        sql = ("SELECT id, at, channel, session_id, agent_id, query, note_name, rank, score,"
               " rerank, content_hash, generation_id, coalesce(project, 'default') AS project,"
               " coalesce(level, 2) AS level FROM recall_log"
               + (" WHERE " + " AND ".join(where) if where else "")
               + " ORDER BY id DESC LIMIT ?")
        return [dict(r) for r in self._q(sql, (*args, max(1, min(int(limit), 2000))))]

    def recall_summary(self, since: datetime.timedelta = datetime.timedelta(days=7)) -> dict:
        cutoff = _ts(datetime.datetime.now(datetime.timezone.utc) - since)
        groups: dict[tuple[str, str], list] = {}
        for r in self._q("SELECT channel, coalesce(profile, '') AS profile, skipped, injected,"
                         " deduplicated, degraded, latency_ms FROM recall_turns WHERE at > ?"
                         " ORDER BY channel, profile", (cutoff,)):
            groups.setdefault((r["channel"], r["profile"]), []).append(r)
        out = []
        for (channel, profile), rows in sorted(groups.items()):
            searched = [r for r in rows if r["skipped"] is None]
            lat = [r["latency_ms"] for r in searched if r["latency_ms"] is not None]
            d = {"channel": channel, "profile": profile, "turns": len(rows),
                 "searched": len(searched),
                 "recalled": sum(1 for r in rows if (r["injected"] or 0) > 0),
                 "notes": sum(int(r["injected"] or 0) for r in rows),
                 "deduplicated": sum(int(r["deduplicated"] or 0) for r in rows),
                 "degraded": sum(1 for r in rows if r["degraded"]),
                 "p50_ms": _percentile(lat, 0.5), "p95_ms": _percentile(lat, 0.95)}
            d["recall_rate"] = round(d["recalled"] / d["searched"], 3) if d["searched"] else None
            out.append(d)
        return {"since_days": since.days, "by_channel": out}

    def list_notes(self, projects: Iterable[str] | None = None) -> list[dict]:
        scope = _scope.normalize(projects)
        if scope == ():
            return []
        g = self.active_generation()
        where, args, lwhere, largs = "", [], "", []
        if scope is not None:
            cond, args = _scope_sql(scope)
            where = " WHERE " + cond
            ps = list(_scope.projects_of(scope))
            lwhere, largs = f" WHERE project IN ({','.join('?' * len(ps))})", ps
        counts = {}
        if g is not None:
            counts = {r[0]: r[1] for r in self._q(
                "SELECT note_id, count(*) FROM chunks WHERE generation_id = ? GROUP BY note_id",
                (g.id,))}
        rows = self._q("SELECT id, name, description, type, priority, source_path, modified,"
                       " modified_source, project, level FROM notes" + where
                       + " ORDER BY name, project", args)
        links = self._q("SELECT project, src, dst FROM links" + lwhere + " ORDER BY dst", largs)
        out_l: dict[tuple, list[str]] = {}
        back: dict[tuple, set[str]] = {}
        seen = {(r["project"], r["name"]) for r in rows}
        for r in links:
            if scope is not None and (r["project"], r["src"]) not in seen:
                continue
            out_l.setdefault((r["project"], r["src"]), []).append(r["dst"])
            back.setdefault((r["project"], r["dst"]), set()).add(r["src"])
        return [{"name": r["name"], "description": r["description"], "type": r["type"],
                 "project": r["project"], "level": _lv.ident(r["level"]),
                 "modified": r["modified"], "date_source": r["modified_source"],
                 "mtime": (_to_dt(r["modified"]).timestamp() if _to_dt(r["modified"])
                           else None),
                 "path": (r["source_path"] or "").rsplit("/", 1)[-1],
                 "priority": bool(r["priority"]), "chunks": counts.get(r["id"], 0),
                 "links": out_l.get((r["project"], r["name"]), []),
                 "backlinks": sorted(back.get((r["project"], r["name"]), ()))}
                for r in rows]

    def stats(self) -> dict:
        g = self.active_generation()
        n = self._q1("SELECT count(*) AS n, max(modified) AS last, max(updated_at) AS upd "
                     "FROM notes")
        upd = _to_dt(n["upd"])
        return {"notes": n["n"], "chunks": g.chunk_count if g else 0,
                "model": g.embed_identity if g else None, "generation": g.id if g else None,
                "last_modified": n["last"], "last_mtime": upd.timestamp() if upd else None}

    # ------------------------------------------------------------------ review helpers
    def review_notes(self, project: str = DEFAULT_PROJECT) -> list[dict]:
        """Rows of ``corthexis.review`` (name, description, dates, body, chunk count)."""
        g = self.active_generation()
        rows = self._q("SELECT n.name, n.description, n.modified, n.modified_source, n.body,"
                       " n.updated_at, (SELECT count(*) FROM chunks c WHERE c.note_id = n.id"
                       " AND c.generation_id = ?) AS chunks FROM notes n WHERE n.project = ?",
                       (g.id if g else -1, project))
        out = []
        for r in rows:
            d = dict(r)
            upd = _to_dt(d.pop("updated_at"))
            d["at"] = upd.timestamp() if upd else 0.0
            out.append(d)
        return out

    def centroids(self, generation: int | Generation | None = None,
                  project: str = DEFAULT_PROJECT) -> dict[str, list[float]]:
        """Mean chunk vector of every note of ``project`` in ``generation``."""
        g = self._require_gen(generation)
        acc: dict[str, list] = {}
        for r in self._q("SELECT n.name, c.embedding FROM chunks c JOIN notes n "
                         "ON n.id = c.note_id WHERE c.generation_id = ? AND n.project = ?",
                         (g.id, project)):
            acc.setdefault(r[0], []).append(_unblob(r[1]).astype(np.float32))
        return {k: np.mean(v, axis=0).tolist() for k, v in acc.items()}

    def renames(self, project: str = DEFAULT_PROJECT) -> dict[str, str]:
        """Deleted note name → the one live note that carries one of its contents."""
        rows = self._q(
            "SELECT DISTINCT old.note_name AS old, cur.note_name AS heir "
            "FROM note_versions old JOIN note_versions cur "
            "ON cur.content_hash = old.content_hash AND cur.note_name <> old.note_name "
            "AND cur.project = old.project "
            "JOIN notes live ON live.name = cur.note_name AND live.project = cur.project "
            "WHERE old.project = ? AND NOT EXISTS (SELECT 1 FROM notes n WHERE "
            "n.name = old.note_name AND n.project = old.project)", (project,))
        heirs: dict[str, set] = {}
        for r in rows:
            heirs.setdefault(r["old"], set()).add(r["heir"])
        return {k: next(iter(v)) for k, v in heirs.items() if len(v) == 1}

    # ------------------------------------------------------------------ search
    def _load_cache(self, g: Generation) -> _GenCache:
        """The in-memory image of the notes and of ``g``'s chunks (reloaded when the
        database changed: own writes, or another process's, seen by store_meta.version)."""
        with self._lock:
            ver = self._version()
            c = self._cache
            if c is not None and c.version == ver and c.gen_id == g.id:
                return c
            con = self._con
            con.execute("BEGIN")
            try:
                c = _GenCache(self._version(), g.id)   # read in the same snapshot
                for i, r in enumerate(con.execute(
                        "SELECT id, name, description, priority, modified, modified_source,"
                        " source_path, project, level, head_tokens, lex_tokens FROM notes"
                        " ORDER BY id")):
                    c.ids.append(r[0])
                    c.pos[r[0]] = i
                    c.meta.append(tuple(r[1:9]))
                    for t in _toks(r[9]):
                        c.head_idx.setdefault(t, []).append(i)
                    for t in _toks(r[10]):
                        c.lex_idx.setdefault(t, []).append(i)
                c.df = {r[0]: int(r[1]) for r in con.execute("SELECT token, df FROM lex_df")}
                c.n_notes = c.df.get("", 0)
                rows = con.execute("SELECT note_id, idx, body, embedding, toks FROM chunks "
                                   "WHERE generation_id = ? ORDER BY note_id, idx",
                                   (g.id,)).fetchall()
            finally:
                con.execute("COMMIT")
            rows = [r for r in rows if r[0] in c.pos]
            rows.sort(key=lambda r: (c.pos[r[0]], r[1]))
            c.c_pos = np.fromiter((c.pos[r[0]] for r in rows), dtype=np.int64, count=len(rows))
            c.c_idx = np.fromiter((r[1] for r in rows), dtype=np.int64, count=len(rows))
            c.c_body = [r[2] for r in rows]
            c.c_toks = [frozenset(_toks(r[4])) for r in rows]
            if rows:
                c.mat = np.frombuffer(b"".join(r[3] for r in rows), dtype="<f2").reshape(
                    len(rows), g.dim).astype(np.float32)
            else:
                c.mat = np.zeros((0, g.dim), dtype=np.float32)
            self._cache = c
            return c

    def search(self, query_vec: Sequence[float] | None, query_text: str, k: int = 8, *,
               generation: int | Generation | None = None, rerank: Reranker | None = None,
               config: SearchConfig | None = None,
               projects: Iterable[str] | None = None, **overrides) -> list[Hit]:
        """Same contract and scoring as ``Store.search`` in its exact mode: every chunk of
        the generation is scored (best chunk cosine per note), every note gets the IDF
        head/body lexical score; then ``search.rank`` (blend or RRF, priority, reranker)."""
        scope = _scope.normalize(projects)
        if scope == ():
            return []
        cfg = config or self.config
        if overrides:
            cfg = SearchConfig(**{**cfg.__dict__, **overrides})
        try:
            g = self._require_gen(generation)
        except StoreError:
            if generation is not None:
                raise
            return []
        qv = _unit16(query_vec, g.dim).astype(np.float32) if query_vec is not None else None
        qtok = sorted(rk.tokens(query_text or ""))
        if qv is None and not qtok:
            raise StoreError("lexical-only search needs at least one keyword")
        c = self._load_cache(g)
        n = len(c.ids)
        if n == 0 or len(c.c_pos) == 0:
            return []
        # lexical score of every note (= the SQL of Store: IDF log(1 + N/df), head/body)
        nn = max(c.n_notes, 1)
        w = {t: math.log(1 + nn / max(c.df.get(t, 0), 1)) for t in qtok}
        tot = sum(w.values()) or 1.0
        body_s = np.zeros(n)
        head_s = np.zeros(n)
        for t, wt in w.items():
            if t in c.lex_idx:
                body_s[c.lex_idx[t]] += wt
            if t in c.head_idx:
                head_s[c.head_idx[t]] += wt
        hs = cfg.head_share
        lex = ((1 - hs) * body_s + hs * head_s) / tot
        # notes in the scope (3.2 / 3.4)
        allowed = np.ones(n, dtype=bool)
        if scope is not None:
            allowed = np.fromiter((_scope.allows(scope, m[6], m[7]) for m in c.meta),
                                  dtype=bool, count=n)
        if qv is not None:
            scores = c.mat @ qv
            # best chunk per note: highest cosine, then lowest idx (c_pos/c_idx are sorted)
            order = np.lexsort((c.c_idx, -scores, c.c_pos))
            first = np.ones(len(order), dtype=bool)
            first[1:] = c.c_pos[order][1:] != c.c_pos[order][:-1]
            best = order[first]
            best = best[allowed[c.c_pos[best]]]
            cand_pos = c.c_pos[best]
            cos = scores[best].astype(np.float64)
            ov = np.zeros(len(best))
        else:
            # lexical-only: notes holding a query word, snippet = chunk with most of them
            picked = np.zeros(n, dtype=bool)
            for t in qtok:
                if c.df.get(t, 0) > 0 and t in c.lex_idx:
                    picked[c.lex_idx[t]] = True
            qset = frozenset(qtok)
            ovs = np.fromiter((len(ct & qset) for ct in c.c_toks), dtype=np.float64,
                              count=len(c.c_toks)) / max(len(qtok), 1)
            keep = (picked & allowed)[c.c_pos]
            idxs = np.nonzero(keep)[0]
            if len(idxs) == 0:
                return []
            order = idxs[np.lexsort((c.c_idx[idxs], -ovs[idxs], c.c_pos[idxs]))]
            first = np.ones(len(order), dtype=bool)
            first[1:] = c.c_pos[order][1:] != c.c_pos[order][:-1]
            best = order[first]
            cand_pos = c.c_pos[best]
            cos = None
            ov = ovs[best]
        # only the head of the blend can reach the top k (or the reranked top): the rest
        # never changes the result of search.rank
        lw = cfg.lexical_weight if cfg.lexical_weight is not None \
            else g.effective_lexical_weight
        keep_n = len(best)
        if cfg.fusion == "linear":
            base = (0.7 * lex[cand_pos] + 0.3 * ov) if cos is None \
                else (1 - lw) * cos + lw * lex[cand_pos]
            if cfg.priority_boost:
                pri = np.fromiter((1.0 + cfg.priority_boost if c.meta[p][2] else 1.0
                                   for p in cand_pos), dtype=np.float64, count=len(cand_pos))
                base = base * pri
            m = max(int(k), int(cfg.rerank_top), 1)
            if keep_n > m + 32:
                # every candidate scoring at least the m-th best (ties included: rank()
                # breaks them by name)
                kth = -np.partition(-base, m - 1)[m - 1]
                sel = np.nonzero(base >= kth - 1e-9)[0]
                best, cand_pos = best[sel], cand_pos[sel]
                cos = None if cos is None else cos[sel]
                ov = ov[sel]
        cands, lexd = [], {}
        for j, (b, p) in enumerate(zip(best, cand_pos)):
            name, desc, pri, mod, msrc, spath, proj, lvl = c.meta[p]
            lexd[name] = float(lex[p])
            cands.append(Candidate(
                note_name=name, description=desc, best_chunk=c.c_body[b],
                cosine=None if cos is None else float(cos[j]),
                chunk_overlap=float(ov[j]), priority=pri, modified=mod, modified_source=msrc,
                source_path=spath, chunk_idx=int(c.c_idx[b]), project=proj, level=lvl))
        degraded = None if qv is not None else (
            "embedding unavailable: lexical-only scoring, degraded recall (no cross-lingual)")
        hits = rk.rank(
            query_text, cands, weights={}, k=k, lexical_weight=lw,
            head_share=cfg.head_share, fusion=cfg.fusion, rrf_k=cfg.rrf_k,
            priority_boost=cfg.priority_boost, rerank=rerank, rerank_top=cfg.rerank_top,
            generation=g.id, degraded=degraded, lexical=lexd)
        return _scope.filter_hits(hits, scope)


def _split_sql(sql: str) -> list[str]:
    """Statements of a schema script (no '--' or ';' inside literals in our schema)."""
    code = "\n".join(ln.split("--", 1)[0] for ln in sql.splitlines())
    return [s.strip() for s in code.split(";") if s.strip()]
