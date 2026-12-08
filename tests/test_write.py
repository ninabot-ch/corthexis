"""memory_write: validation, near-duplicate refusal, update/append, path safety, secrets,
giant notes. No Postgres: the duplicate finder is injected."""
import pytest

from corthexis import server, write
from corthexis.notes import parse_note
from corthexis.write import write_note


@pytest.fixture
def mem(tmp_path, monkeypatch):
    for k in ("RECALL_PROJECTS", "MEMORY_PROJECT", "REVIEW_GIANT_WORDS", "REVIEW_DUP_COSINE",
              "MCP_WRITE"):
        monkeypatch.delenv("CORTHEXIS_" + k, raising=False)
        monkeypatch.delenv("SOKKAN_" + k, raising=False)
    d = tmp_path / "notes"
    d.mkdir()
    return d


def none(_name, _text):
    return []


def w(mem, name="deploy-runbook", desc="How the service is deployed", body="Run promote.",
      **kw):
    kw.setdefault("finder", none)
    return write_note(name, desc, body, memory_dir=mem, **kw)


def test_create_writes_valid_frontmatter_and_file_name(mem):
    r = w(mem, desc="Why: the deploy goes through promote.sh: never by hand")
    assert r["ok"] and r["action"] == "created"
    f = mem / "deploy_runbook.md"
    assert r["path"] == str(f)
    raw = f.read_text()
    assert "description: >-" in raw
    n = parse_note(raw, f.name)
    assert n.yaml_ok and n.name == "deploy-runbook" and n.type == "project"
    assert n.description == "Why: the deploy goes through promote.sh: never by hand"
    assert n.body == "Run promote."
    assert not [p for p in mem.iterdir() if p.suffix == ".tmp"]


@pytest.mark.parametrize("name", ["", "Deploy", "deploy_runbook", "a/b", "../x", "a..b",
                                  "-x", "x-", "a b", "x" * 81])
def test_bad_names_refused(mem, name):
    r = w(mem, name=name)
    assert not r["ok"] and r["action"] == "refused"
    assert list(mem.iterdir()) == []


@pytest.mark.parametrize("desc", ["", "  ", "two\nlines", "x" * 301])
def test_bad_descriptions_refused(mem, desc):
    assert not w(mem, desc=desc)["ok"]


def test_bad_type_mode_and_body(mem):
    assert not w(mem, type="whatever")["ok"]
    assert not w(mem, mode="replace")["ok"]
    assert not w(mem, body="  ")["ok"]
    assert not w(mem, body="---\nname: x\n---\nhi")["ok"]


def test_existing_note_is_never_overwritten_by_create(mem):
    assert w(mem)["ok"]
    r = w(mem, body="other")
    assert not r["ok"] and "update" in r["error"]
    assert "Run promote." in (mem / "deploy_runbook.md").read_text()


def test_close_note_refuses_create_and_force_passes(mem):
    def finder(name, text):
        return [{"note_name": "deploy-notes", "cosine": 0.93, "description": "d"},
                {"note_name": "unrelated", "cosine": 0.4, "description": ""}]
    r = w(mem, finder=finder)
    assert not r["ok"] and r["duplicates"][0]["note_name"] == "deploy-notes"
    assert len(r["duplicates"]) == 1 and "update" in r["error"]
    assert not (mem / "deploy_runbook.md").exists()
    r = w(mem, finder=finder, force=True)
    assert r["ok"] and r["duplicates"] and any("force" in x for x in r["warnings"])


def test_dup_threshold_is_the_reviews(mem, monkeypatch):
    monkeypatch.setenv("CORTHEXIS_REVIEW_DUP_COSINE", "0.5")
    r = w(mem, finder=lambda n, t: [{"note_name": "x", "cosine": 0.6}])
    assert not r["ok"]


def test_finder_down_warns_but_writes(mem):
    def boom(n, t):
        raise RuntimeError("store down")
    r = w(mem, finder=boom)
    assert r["ok"] and any("unavailable" in x for x in r["warnings"])


def test_update_keeps_frontmatter_and_description(mem):
    w(mem)
    p = mem / "deploy_runbook.md"
    p.write_text(p.read_text().replace("metadata:", "priority: high\nmetadata:"))
    r = w(mem, desc="", body="New body.", mode="update")
    assert r["ok"] and r["action"] == "updated"
    n = parse_note(p.read_text(), p.name)
    assert n.body == "New body." and n.description == "How the service is deployed"
    assert n.priority == 1 and n.type == "project"
    w(mem, desc="Changed", body="Again.", mode="update")
    assert parse_note(p.read_text(), p.name).description == "Changed"


def test_update_and_append_need_an_existing_note(mem):
    for mode in ("update", "append"):
        r = w(mem, mode=mode)
        assert not r["ok"] and "create" in r["error"]


def test_append_adds_a_dated_section(mem):
    w(mem)
    r = w(mem, desc="", body="Second fact.", mode="append", today="2026-12-08")
    assert r["ok"] and r["action"] == "appended"
    n = parse_note((mem / "deploy_runbook.md").read_text(), "deploy_runbook.md")
    assert n.body == "Run promote.\n\n## 2026-12-08\n\nSecond fact."
    assert n.description == "How the service is deployed"


def test_dry_run_writes_nothing(mem):
    r = w(mem, dry_run=True)
    assert r["ok"] and r["action"] == "would-create" and r["dry_run"]
    assert list(mem.iterdir()) == []


@pytest.mark.parametrize("name", ["../escape", "a/../../b", "/etc/passwd"])
def test_path_traversal(mem, name):
    assert not w(mem, name=name)["ok"]
    assert not any(mem.parent.glob("*.md"))


def test_symlink_out_is_refused(mem, tmp_path):
    target = tmp_path / "outside.md"
    target.write_text("---\nname: x\ndescription: d\n---\nprecious\n")
    (mem / "deploy_runbook.md").symlink_to(target)
    for mode in ("update", "append", "create"):
        assert not w(mem, mode=mode)["ok"]
    assert target.read_text().endswith("precious\n")


@pytest.mark.parametrize("secret", [
    "key sk-" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ",
    "token ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7",
    "id AKIA" + "IOSFODNN7EXAMPL3",
    "-----BEGIN RSA PRIVATE KEY-----\nMIIE",
])
def test_secret_refused_and_not_echoed(mem, secret):
    r = w(mem, body=f"config: {secret}")
    assert not r["ok"] and "secret" in r["error"]
    assert secret[-8:] not in str(r)
    assert list(mem.iterdir()) == []


def test_placeholder_key_is_not_a_secret(mem):
    assert w(mem, body="set OPENAI_API_KEY=sk-your-key-here-xxxxxxxxxxxxxxxxxxxx")["ok"]


def test_giant_warns_then_refuses(mem, monkeypatch):
    monkeypatch.setenv("CORTHEXIS_REVIEW_GIANT_WORDS", "50")
    r = w(mem, body="word " * 60)
    assert r["ok"] and any("giant" in x for x in r["warnings"])
    r = w(mem, name="big-one", body="word " * 101)
    assert not r["ok"] and "split" in r["error"] and not (mem / "big_one.md").exists()
    assert w(mem, name="big-one", body="word " * 101, force=True)["ok"]


def test_append_counts_the_whole_note(mem, monkeypatch):
    monkeypatch.setenv("CORTHEXIS_REVIEW_GIANT_WORDS", "50")
    w(mem, body="word " * 60)
    assert not w(mem, body="word " * 45, mode="append")["ok"]


def test_project_and_scope(mem, monkeypatch):
    monkeypatch.setenv("CORTHEXIS_MEMORY_PROJECT", "radio")
    assert not w(mem, project="shared")["ok"]
    assert w(mem, project="radio", scope=["radio"])["ok"]
    assert not w(mem, name="other-one", scope=["shared"])["ok"]        # project not in scope
    assert not w(mem, name="other-two", scope=["radio@1"])["ok"]       # clearance below default
    assert not w(mem, name="other-three", scope=[])["ok"]              # empty scope = nothing
    monkeypatch.setenv("CORTHEXIS_RECALL_PROJECTS", "shared")          # env scope applies
    assert not write_note("env-scoped", "d", "b", memory_dir=mem, finder=none)["ok"]


def test_note_above_the_clearance_is_not_writable(mem):
    (mem / "secret_plan.md").write_text(
        "---\nname: secret-plan\ndescription: d\nclassification: confidential\n---\nbody\n")
    assert not w(mem, name="secret-plan", mode="update", scope=["default"])["ok"]
    assert w(mem, name="secret-plan", mode="update", scope=["default@3"])["ok"]


def test_default_finder_uses_search_cosine(mem, monkeypatch):
    from corthexis import service
    seen = {}

    def fake(q, k, **kw):
        seen.update(kw)
        return [{"note_name": "near", "cosine": 0.9, "description": "x"}]
    monkeypatch.setattr(service, "search", fake)
    r = write_note("fresh-note", "d", "b", memory_dir=mem)
    assert not r["ok"] and r["duplicates"][0]["note_name"] == "near"
    assert seen["projects"] == ["default"]
    monkeypatch.setattr(service, "search", lambda *a, **k: [{"error": "db down"}])
    assert write_note("fresh-note", "d", "b", memory_dir=mem)["ok"]


def test_mcp_write_default_and_switch(monkeypatch):
    for k in ("MCP_WRITE", "RECALL_PROJECTS"):
        monkeypatch.delenv("CORTHEXIS_" + k, raising=False)
        monkeypatch.delenv("SOKKAN_" + k, raising=False)
    monkeypatch.setenv("CORTHEXIS_DATABASE_URL", "postgresql://cx@db/cx")
    assert not server.write_enabled()                               # server: read-only
    monkeypatch.setenv("CORTHEXIS_DATABASE_URL", "sqlite:////tmp/cx/index.db")
    assert server.write_enabled()                                   # local, single user
    monkeypatch.setenv("CORTHEXIS_RECALL_PROJECTS", "radio")
    assert server.write_enabled()                                   # one project
    monkeypatch.setenv("CORTHEXIS_RECALL_PROJECTS", "radio,shared@1")
    assert not server.write_enabled()                               # several: opt in
    monkeypatch.setenv("CORTHEXIS_MCP_WRITE", "1")
    assert server.write_enabled()
    monkeypatch.setenv("CORTHEXIS_MCP_WRITE", "0")
    monkeypatch.delenv("CORTHEXIS_RECALL_PROJECTS")
    assert not server.write_enabled()


def test_mcp_tool_writes_through_write_note(mem, monkeypatch):
    monkeypatch.setenv("CORTHEXIS_MEMORY_DIR", str(mem))
    monkeypatch.setattr(write, "_default_finder", lambda p, s: none)
    r = server.memory_write("mcp-note", "From an agent", "Fact.")
    assert r["ok"] and (mem / "mcp_note.md").exists()
    assert not server.memory_write("Bad Name", "d", "b")["ok"]


def test_calibrated_thresholds_follow_the_local_model(monkeypatch):
    from corthexis import calib
    from corthexis.review import ReviewConfig
    from corthexis.write import _write_dup_threshold
    for k in ("REVIEW_DUP_COSINE", "REVIEW_CONTRADICT_LOW", "WRITE_DUP_COSINE", "LOCAL_MODEL",
              "LEGACY_MODEL", "EMBED_MODEL"):
        monkeypatch.delenv("CORTHEXIS_" + k, raising=False)
        monkeypatch.delenv("SOKKAN_" + k, raising=False)
    cfg = ReviewConfig.from_env()
    assert (cfg.dup_cosine, cfg.contradict_low) == (0.86, 0.72)      # server models: unchanged
    assert _write_dup_threshold(cfg) == 0.86
    monkeypatch.setenv("CORTHEXIS_LOCAL_MODEL", "intfloat/multilingual-e5-small")
    cfg = ReviewConfig.from_env()
    assert (cfg.dup_cosine, cfg.contradict_low) == (calib.E5.review_dup, calib.E5.contradict_low)
    assert _write_dup_threshold(cfg) == calib.E5.write_dup
    monkeypatch.setenv("CORTHEXIS_REVIEW_DUP_COSINE", "0.9")             # explicit wins
    assert ReviewConfig.from_env().dup_cosine == 0.9
    assert _write_dup_threshold(ReviewConfig.from_env()) == 0.9
