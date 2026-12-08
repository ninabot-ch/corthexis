"""The two store backends for the parametrized store tests.

``postgres`` needs CORTHEXIS_TEST_PG_DSN (a server where the test may create and drop
databases) and is skipped without it; ``sqlite`` always runs (one file in tmp_path).
"""
import os
import uuid

import pytest

DSN = os.environ.get("CORTHEXIS_TEST_PG_DSN", "")
BACKENDS = ("postgres", "sqlite")

needs_pg = pytest.mark.skipif(not DSN, reason="CORTHEXIS_TEST_PG_DSN not set (needs Postgres)")
backend_params = [pytest.param("postgres", marks=needs_pg), "sqlite"]


class Backend:
    """Creates fresh databases of one kind and drops them at the end."""

    def __init__(self, kind, tmp_path):
        self.kind = kind
        self.tmp = tmp_path
        self.made = []

    def dsn(self):
        """A DSN of a new, empty database."""
        if self.kind == "sqlite":
            return f"sqlite:///{self.tmp}/cx_{uuid.uuid4().hex[:10]}.db"
        import psycopg
        name = "cx_test_" + uuid.uuid4().hex[:10]
        with psycopg.connect(DSN, autocommit=True) as con:
            con.execute(f"CREATE DATABASE {name}")
        self.made.append(name)
        return DSN.rsplit("/", 1)[0] + "/" + name

    def store_class(self):
        if self.kind == "sqlite":
            from corthexis.sqlitestore import SQLiteStore
            return SQLiteStore
        from corthexis.store import Store
        return Store

    def open(self, dsn=None, **kw):
        from corthexis.storebase import open_store
        return open_store(dsn or self.dsn(), **kw)

    def cleanup(self):
        if not self.made:
            return
        import psycopg
        with psycopg.connect(DSN, autocommit=True) as con:
            for name in self.made:
                con.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


def lex_df(store) -> dict:
    """{token: df} of either store ('' = number of notes)."""
    if getattr(store, "backend", "") == "sqlite":
        return store.lex_df()
    with store.pool.connection() as con:
        return {r["token"]: r["df"] for r in con.execute("SELECT token, df FROM lex_df")}


def sql_rows(store, sql, args=()):
    """Raw rows (dicts) of a portable query: ``?`` placeholders on both backends."""
    if getattr(store, "backend", "") == "sqlite":
        return [dict(r) for r in store._q(sql, args)]
    with store.pool.connection() as con:
        return con.execute(sql.replace("?", "%s"), args).fetchall()
