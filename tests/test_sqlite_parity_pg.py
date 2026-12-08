"""Parity of the two stores: the same corpus, indexed by the same indexer with the same
deterministic embedder, gives the same search results on SQLite and on Postgres.

Corpus = the recall bench's fictional memory + examples/agent-memory, indexed through
``IndexRunner`` (normalisation, chunking, dates, links: the real path). Queries = every
note's description, the bench scenarios, and keyword-only variants.

Measured gap: none in the top k (names, order, snippets); scores agree to float16
rounding (Postgres computes the cosine on halfvec, SQLite on the same float16 values
widened to float32). This holds while the generation is below ``exact_max_chunks``
(20 000 chunks): above it Postgres probes HNSW (approximate) and SQLite still scans
exactly. Needs CORTHEXIS_TEST_PG_DSN (Postgres side); the SQLite-only checks run always.
"""
import shutil
from pathlib import Path

import pytest

from corthexis import bench_recall as B
from corthexis.indexer import IndexConfig, IndexRunner
from store_backends import Backend, needs_pg
from test_recall_pg import BowEmbedder

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "agent-memory"
K = 8


def _corpus(tmp: Path) -> Path:
    mem = B.write_corpus(tmp / "memory")
    if EXAMPLES.is_dir():
        for p in EXAMPLES.glob("*.md"):
            shutil.copy(p, mem / p.name)
    return mem


def _index(store, mem: Path):
    runner = IndexRunner(lambda: store, BowEmbedder, IndexConfig(memory_dir=mem),
                         log=lambda m: None)
    assert runner.run_once() is not None, runner.last_error
    return store.active_generation()


def _queries(store) -> list[str]:
    qs = [n["description"] for n in store.list_notes() if n["description"]]
    qs += [q for q, _ in B.SCENARIOS] + list(B.FILLER)
    qs += ["cardboard packaging supplier", "gpu render node", "http 202 accepted",
           "frontmatter dates", "chrome profile lock", "wifi password"]
    return qs


def _top(store, q, *, dense=True, **kw):
    qv = BowEmbedder().embed_query(q) if dense else None
    return [(h.note_name, round(h.score, 3), h.snippet) for h in store.search(qv, q, K, **kw)]


@pytest.fixture()
def pair(tmp_path):
    """The same corpus indexed into SQLite and into Postgres."""
    mem_s = _corpus(tmp_path / "s")
    sq = Backend("sqlite", tmp_path)
    pg = Backend("postgres", tmp_path)
    s1 = sq.open()
    s2 = pg.open()
    try:
        _index(s1, mem_s)
        _index(s2, _corpus(tmp_path / "p"))
        yield s1, s2
    finally:
        s1.close()
        s2.close()
        pg.cleanup()


@needs_pg
def test_search_top_k_is_the_same_on_sqlite_and_postgres(pair):
    s1, s2 = pair
    assert s1.note_names(s1.active_generation().id) == s2.note_names(s2.active_generation().id)
    assert s1.active_generation().chunk_count == s2.active_generation().chunk_count
    qs = _queries(s1)
    assert len(qs) >= 20
    for q in qs:
        a, b = _top(s1, q), _top(s2, q)
        assert [x[0] for x in a] == [x[0] for x in b], q
        assert [x[2] for x in a] == [x[2] for x in b], q          # same best chunk
        for (_, sa, _), (_, sb, _) in zip(a, b):
            assert sa == pytest.approx(sb, abs=2e-3), q


@needs_pg
def test_lexical_only_rrf_and_scoped_search_agree(pair):
    s1, s2 = pair
    for q in _queries(s1)[:15]:
        assert [x[0] for x in _top(s1, q, dense=False)] == \
            [x[0] for x in _top(s2, q, dense=False)], q
        assert [x[0] for x in _top(s1, q, fusion="rrf")] == \
            [x[0] for x in _top(s2, q, fusion="rrf")], q
        assert [x[0] for x in _top(s1, q, projects=["default"])] == \
            [x[0] for x in _top(s2, q, projects=["default"])], q
        assert _top(s1, q, projects=["other"]) == _top(s2, q, projects=["other"]) == []


@needs_pg
def test_listing_stats_and_links_agree(pair):
    s1, s2 = pair
    strip = ("mtime",)
    l1 = [{k: v for k, v in n.items() if k not in strip} for n in s1.list_notes()]
    l2 = [{k: v for k, v in n.items() if k not in strip} for n in s2.list_notes()]
    assert l1 == l2
    for n in s1.note_names():
        assert s1.links(n) == {**s2.links(n), "links": [dict(x) for x in s2.links(n)["links"]],
                               "backlinks": [dict(x) for x in s2.links(n)["backlinks"]]}
    st1, st2 = s1.stats(), s2.stats()
    assert (st1["notes"], st1["chunks"], st1["model"]) == (st2["notes"], st2["chunks"],
                                                            st2["model"])


def test_sqlite_index_is_one_file_and_reopens(tmp_path):
    """Zero-config: the URL names one file; a second store on it (another process: the
    hook) sees the index, the cache follows the other store's writes."""
    mem = _corpus(tmp_path)
    url = f"sqlite:///{tmp_path}/index.db"
    from corthexis.storebase import open_store
    a = open_store(url)
    b = open_store(url, migrate=False)
    try:
        _index(a, mem)
        q = "cardboard packaging supplier"
        assert _top(a, q) == _top(b, q) and _top(b, q)
        a.delete_note("packaging-supplier")
        assert "packaging-supplier" not in [x[0] for x in _top(b, q)]
    finally:
        a.close()
        b.close()
    assert (tmp_path / "index.db").exists()


def test_hook_recalls_in_process_on_sqlite(tmp_path, monkeypatch, capsys):
    """No service running: the command hook falls back to an in-process recall, which
    opens the SQLite store named by CORTHEXIS_DATABASE_URL (no Postgres anywhere)."""
    import io
    import json
    import sys

    from corthexis import hook
    from corthexis import recall as R
    from corthexis.storebase import open_store

    url = f"sqlite:///{tmp_path}/index.db"
    st = open_store(url)
    try:
        _index(st, _corpus(tmp_path))
    finally:
        st.close()
    monkeypatch.setenv("CORTHEXIS_DATABASE_URL", url)
    monkeypatch.setenv("CORTHEXIS_URL", "http://127.0.0.1:9")    # nothing listens there
    monkeypatch.setenv("CORTHEXIS_TOKEN", "t" * 40)
    monkeypatch.setenv("CORTHEXIS_RECALL_THRESHOLD", "0")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(R, "query_embedder", lambda store: BowEmbedder())
    raw = json.dumps({"hook_event_name": "UserPromptSubmit", "session_id": "s1",
                      "prompt": "We are running out of cardboard shipping boxes, who is the "
                                "packaging supplier to reorder from?"}).encode()
    monkeypatch.setattr(sys, "stdin", type("S", (), {"buffer": io.BytesIO(raw)})())
    assert hook.run() == 0
    out = json.loads(capsys.readouterr().out)
    assert "packaging-supplier" in out["hookSpecificOutput"]["additionalContext"]
    st = open_store(url)
    try:
        assert "packaging-supplier" in st.recalled_notes("s1")
    finally:
        st.close()
