"""What the two store backends share, and the factory that picks one.

* ``corthexis.store.Store``         Postgres + pgvector (HNSW): the default, multi-user;
* ``corthexis.sqlitestore.SQLiteStore``  one SQLite file + numpy brute force: zero-config,
  one user, a few thousand notes (no Docker, no Postgres).

``open_store()`` reads ``CORTHEXIS_DATABASE_URL`` (or a DSN given to it): ``sqlite:///…``
selects SQLite, anything else is handed to the Postgres store unchanged. This module never
imports psycopg, so the SQLite path stays stdlib + numpy.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass

from . import scope as _scope
from . import search as rk
from .config import env, env_int

__all__ = ["Generation", "SearchConfig", "StoreError", "DimensionMismatch", "ProjectView",
           "open_store", "is_sqlite_dsn", "sqlite_path"]


@dataclass
class Generation:
    """contract.Generation plus the store's bookkeeping (dates as ISO 8601 strings)."""
    id: int
    embed_identity: str
    dim: int
    created_at: str
    status: str
    activated_at: str | None = None
    retired_at: str | None = None
    chunk_count: int = 0
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64
    index_built: bool = False
    lexical_weight: float | None = None   # dense/lexical blend suited to this model

    @property
    def effective_lexical_weight(self) -> float:
        return self.lexical_weight if self.lexical_weight is not None \
            else rk.default_lexical_weight(self.embed_identity)

    @property
    def table(self) -> str:
        return f"chunks_g{int(self.id)}"


@dataclass
class SearchConfig:
    """Knobs of the search (defaults tuned on the 300-question bench).

    ``lexical_weight`` None = the weight of the searched generation: the one stored at its
    creation (``create_generation(..., lexical_weight=embed.lexical_weight())``), else the
    one of its model family (``search.default_lexical_weight``). A number forces it."""
    lexical_weight: float | None = None
    head_share: float = rk.DEFAULT_HEAD_SHARE
    fusion: str = "linear"            # linear | rrf
    rrf_k: int = rk.DEFAULT_RRF_K
    priority_boost: float = 0.0       # multiplicative, e.g. 0.08 (SOKKAN 2.x default)
    rerank_top: int = rk.DEFAULT_RERANK_TOP
    # Below this many chunks the generation is scanned exactly (no HNSW): small corpora get
    # exactly the ranking of a brute-force search, at a cost of a few ms. (The SQLite store
    # always scans exactly.)
    exact_max_chunks: int = 20_000
    dense_candidates: int = 100       # chunks taken from HNSW
    lexical_candidates: int = 50      # notes taken from the lexical index
    ef_search: int = 200              # hnsw.ef_search; bench 250k: recall@10 0.96 at 100, 1.0 at 200
    # a query word present in more than this share of the notes is not used to PICK
    # lexical candidates (it still counts in their score): it would select half the corpus
    lexical_filter_df: float = 0.02
    lexical_filter_min_df: int = 50
    lexical_fallback_max_df: int = 2000

    @classmethod
    def from_env(cls, **overrides) -> "SearchConfig":
        """``CORTHEXIS_<KNOB>`` (or the ``SOKKAN_<KNOB>`` of 2.x installs)."""
        def f(name, default):
            raw = env(name)
            try:
                return float(raw) if raw is not None else default
            except ValueError:
                return default
        d = cls()
        cfg = cls(
            lexical_weight=f("LEXICAL_WEIGHT", None),
            head_share=f("HEAD_SHARE", d.head_share),
            fusion=(env("SEARCH_FUSION") or d.fusion).lower(),
            rrf_k=env_int("RRF_K", d.rrf_k),
            priority_boost=f("PRIORITY_BOOST", d.priority_boost),
            rerank_top=env_int("RERANK_TOP", d.rerank_top),
            exact_max_chunks=env_int("SEARCH_EXACT_MAX_CHUNKS", d.exact_max_chunks),
            dense_candidates=env_int("SEARCH_DENSE_CANDIDATES", d.dense_candidates),
            lexical_candidates=env_int("SEARCH_LEXICAL_CANDIDATES", d.lexical_candidates),
            ef_search=env_int("HNSW_EF_SEARCH", d.ef_search),
        )
        return cls(**{**cfg.__dict__, **overrides})


class StoreError(RuntimeError):
    pass


class DimensionMismatch(StoreError):
    pass


def _iso(v) -> str | None:
    """Dates are carried as ISO 8601 strings (contract); kept verbatim when already one."""
    if v is None or v == "":
        return None
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    return str(v)


def _to_dt(v) -> datetime.datetime | None:
    if v is None or v == "":
        return None
    if isinstance(v, datetime.datetime):
        return v if v.tzinfo else v.replace(tzinfo=datetime.timezone.utc)
    if isinstance(v, datetime.date):
        return datetime.datetime(v.year, v.month, v.day, tzinfo=datetime.timezone.utc)
    try:
        d = datetime.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=datetime.timezone.utc)


class ProjectView:
    """A store bound to one project for every NAME-keyed call (3.2: names are unique per
    project). The indexer of a project's directory, and the date / drift / migration code
    it drives, see only that project's notes and history through it; any other attribute
    is the store's own."""

    def __init__(self, store, project: str):
        if not _scope.valid_project(project):
            raise StoreError(f"invalid project name: {project!r}")
        self._store = store
        self.project = project

    def __getattr__(self, name):
        return getattr(self._store, name)

    def get_note(self, name):
        return self._store.get_note(name, self.project)

    def delete_note(self, name, generation=None):
        return self._store.delete_note(name, generation, project=self.project)

    def get_chunks(self, name, generation=None):
        return self._store.get_chunks(name, generation, project=self.project)

    def note_names(self, generation=None, *, project=None):
        return self._store.note_names(generation, project=self.project)

    def note_seen(self, name):
        return self._store.note_seen(name, self.project)

    def record_seen(self, rec):
        return self._store.record_seen(rec, self.project)

    def find_seen(self, content_hashes):
        return self._store.find_seen(content_hashes, self.project)

    def note_versions(self, name, limit=20):
        return self._store.note_versions(name, limit, self.project)

    def set_links(self, src, dsts):
        return self._store.set_links(src, dsts, self.project)

    def links(self, name):
        return self._store.links(name, self.project)

    def seen_count(self):
        return self._store.seen_count(self.project)


# --------------------------------------------------------------------------- factory

def is_sqlite_dsn(dsn: str | None) -> bool:
    return bool(dsn) and str(dsn).strip().lower().startswith("sqlite:")


def sqlite_path(dsn: str) -> str:
    """``sqlite:////abs/index.db`` → ``/abs/index.db``; ``sqlite:///rel.db`` → ``rel.db``;
    ``sqlite:///:memory:`` → ``:memory:``; a ``~`` is expanded."""
    import os

    rest = str(dsn).strip()[len("sqlite:"):]
    if rest.startswith("///"):
        path = rest[3:]
    elif rest.startswith("//"):
        path = rest[2:]
    else:
        path = rest
    path = path.split("?", 1)[0]
    if not path:
        raise StoreError(f"no file in the SQLite URL {dsn!r} (sqlite:////abs/path/index.db)")
    return path if path == ":memory:" else os.path.expanduser(path)


def open_store(dsn: str | None = None, **kw):
    """The store of ``dsn`` (default ``CORTHEXIS_DATABASE_URL``): SQLite for a
    ``sqlite:///`` URL, else Postgres — with the same keyword arguments as ``Store``
    (``config``, ``migrate``, ``min_size``, ``max_size``, ``connect_timeout``; the pool
    knobs are ignored by SQLite)."""
    dsn = dsn or env("DATABASE_URL") or ""
    if is_sqlite_dsn(dsn):
        from .sqlitestore import SQLiteStore
        return SQLiteStore(dsn, **kw)
    from .store import Store
    return Store(dsn or None, **kw)
