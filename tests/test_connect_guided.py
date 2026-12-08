"""Guided connectors (cursor, vscode, cline, zed, agents-md) and the MCP registry manifest —
always with a temporary HOME and XDG folders: no file of the real user is read or written."""
import json
import re
import stat
import sys
from pathlib import Path

import pytest

from corthexis import connect
from corthexis.cli import main as cli_main

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(h / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(h / ".local" / "share"))
    for v in ("CLAUDE_CONFIG_DIR", "CORTHEXIS_CONFIG_FILE", "CORTHEXIS_DATABASE_URL",
              "CLINE_MCP_SETTINGS_PATH"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("PATH", str(h / "bin"))     # no real `code` can ever be found
    return h


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


def run(*argv):
    return cli_main(list(argv))


def snapshot(root: Path) -> dict:
    return {str(p): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


def assert_clean(root: Path, home: Path):
    """A versioned file holds no token, no absolute path of this machine."""
    for p in root.rglob("*"):
        if p.is_file() and not p.name.endswith(".bak"):
            t = p.read_text()
            assert str(home) not in t and sys.executable not in t and str(root) not in t, p
            assert not re.search(r"(?i)token|bearer|api[_-]?key|secret", t), p


# --------------------------------------------------------------------------- --list
def test_list_shows_levels(capsys):
    assert run("connect", "--list") == 0
    out = capsys.readouterr().out
    for name in ("cursor", "vscode", "cline", "zed", "agents-md"):
        assert re.search(rf"^{name}\s+guided", out, re.M), name


# --------------------------------------------------------------------------- cursor
def test_cursor_project_roundtrip(home, proj, capsys):
    args = ("--scope", "project", "--project-dir", str(proj), "--no-cli")
    assert run("connect", "cursor", *args) == 0
    mcp = json.loads((proj / ".cursor/mcp.json").read_text())
    assert mcp["mcpServers"]["corthexis"] == {"command": "corthexis", "args": ["mcp"]}
    rules = (proj / ".cursor/rules/corthexis.mdc").read_text()
    assert rules.startswith("---\n") and "alwaysApply: true" in rules
    assert "memory_search" in rules and connect.BEGIN in rules and connect.END in rules
    assert_clean(proj, home)
    before = snapshot(proj)
    assert run("connect", "cursor", *args) == 0          # idempotent
    assert snapshot(proj) == before
    assert not list(proj.rglob("*.bak"))
    assert run("disconnect", "cursor", *args) == 0
    assert not (proj / ".cursor/rules/corthexis.mdc").exists()
    assert (proj / ".cursor/rules/corthexis.mdc.bak").exists()
    assert json.loads((proj / ".cursor/mcp.json").read_text()) == {}


def test_cursor_keeps_foreign_servers_and_backs_up(home, proj):
    f = proj / ".cursor/mcp.json"
    f.parent.mkdir()
    f.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
    args = ("--scope", "project", "--project-dir", str(proj), "--no-cli")
    assert run("connect", "cursor", *args) == 0
    assert (proj / ".cursor/mcp.json.bak").read_text() == json.dumps(
        {"mcpServers": {"other": {"command": "x"}}})
    assert set(json.loads(f.read_text())["mcpServers"]) == {"other", "corthexis"}
    assert run("disconnect", "cursor", *args) == 0
    assert json.loads(f.read_text()) == {"mcpServers": {"other": {"command": "x"}}}


def test_cursor_dry_run_changes_nothing(home, proj, capsys):
    assert run("connect", "cursor", "--scope", "project", "--project-dir", str(proj),
               "--dry-run") == 0
    assert not (proj / ".cursor").exists()
    out = capsys.readouterr().out
    assert "dry run" in out and "corthexis.mdc" in out


def test_cursor_user_scope_writes_mcp_only(home, capsys):
    assert run("connect", "cursor", "--no-cli") == 0
    mcp = json.loads((home / ".cursor/mcp.json").read_text())
    assert mcp["mcpServers"]["corthexis"]["args"][-1] == "mcp"
    assert not (home / ".cursor/rules").exists()
    assert "no verified global rules" in capsys.readouterr().out
    assert run("disconnect", "cursor") == 0
    assert json.loads((home / ".cursor/mcp.json").read_text()) == {}


def test_cursor_refuses_foreign_server_and_foreign_rules(home, proj, capsys):
    args = ("--scope", "project", "--project-dir", str(proj))
    f = proj / ".cursor/mcp.json"
    f.parent.mkdir()
    f.write_text(json.dumps({"mcpServers": {"corthexis": {"url": "https://x/mcp"}}}))
    assert run("connect", "cursor", *args) == 1
    f.unlink()
    r = proj / ".cursor/rules/corthexis.mdc"
    r.parent.mkdir(parents=True)
    r.write_text("mine\n")
    assert run("connect", "cursor", *args) == 1
    assert r.read_text() == "mine\n"
    assert run("disconnect", "cursor", *args) == 0       # not ours: left alone
    assert r.read_text() == "mine\n"


# --------------------------------------------------------------------------- vscode
def test_vscode_project_roundtrip_shared_instructions(home, proj):
    ci = proj / ".github/copilot-instructions.md"
    ci.parent.mkdir()
    ci.write_text("# Team rules\n\nBe kind.\n")
    args = ("--scope", "project", "--project-dir", str(proj))
    assert run("connect", "vscode", *args) == 0
    cfg = json.loads((proj / ".vscode/mcp.json").read_text())
    assert cfg["servers"]["corthexis"] == {"type": "stdio", "command": "corthexis",
                                           "args": ["mcp"]}
    text = ci.read_text()
    assert text.startswith("# Team rules\n\nBe kind.\n") and connect.BEGIN in text
    assert (proj / ".github/copilot-instructions.md.bak").read_text() == \
        "# Team rules\n\nBe kind.\n"
    assert_clean(proj, home)
    before = snapshot(proj)
    assert run("connect", "vscode", *args) == 0
    assert snapshot(proj) == before                       # idempotent, one single block
    assert ci.read_text().count(connect.BEGIN) == 1
    assert run("disconnect", "vscode", *args) == 0
    assert ci.read_text() == "# Team rules\n\nBe kind.\n"   # only our block is gone
    assert json.loads((proj / ".vscode/mcp.json").read_text()) == {}


def test_vscode_disconnect_deletes_a_file_that_was_only_ours(home, proj):
    args = ("--scope", "project", "--project-dir", str(proj))
    assert run("connect", "vscode", *args) == 0
    assert run("disconnect", "vscode", *args) == 0
    assert not (proj / ".github/copilot-instructions.md").exists()


def test_vscode_user_uses_code_cli_when_present(home, tmp_path, monkeypatch, capsys):
    bindir = home / "bin"
    bindir.mkdir()
    log = tmp_path / "code.log"
    code = bindir / "code"
    code.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {log}\n')
    code.chmod(code.stat().st_mode | stat.S_IEXEC)
    assert run("connect", "vscode", "--dry-run") == 0
    assert not log.exists() and "would run" in capsys.readouterr().out
    assert run("connect", "vscode") == 0
    lines = log.read_text().splitlines()
    assert lines[0] == "--add-mcp"
    spec = json.loads(lines[1])
    assert spec["name"] == "corthexis" and spec["type"] == "stdio" and spec["args"][-1] == "mcp"


def test_vscode_user_without_code_prints_only(home, capsys):
    assert run("connect", "vscode") == 0
    out = capsys.readouterr().out
    assert "`code` not found" in out and '"servers"' in out
    assert not any(home.rglob("mcp.json"))


# --------------------------------------------------------------------------- cline
def test_cline_user_and_project(home, proj, monkeypatch):
    assert run("connect", "cline", "--no-cli") == 0
    cfg = home / ".cline/data/settings/cline_mcp_settings.json"
    assert json.loads(cfg.read_text())["mcpServers"]["corthexis"]["args"][-1] == "mcp"
    rules = home / "Documents/Cline/Rules/corthexis.md"
    assert "memory_search" in rules.read_text()
    before = snapshot(home)
    assert run("connect", "cline") == 0
    assert snapshot(home) == before
    assert run("disconnect", "cline") == 0
    assert not rules.exists() and json.loads(cfg.read_text()) == {}
    # project scope: rules only, no MCP file
    args = ("--scope", "project", "--project-dir", str(proj))
    assert run("connect", "cline", *args) == 0
    assert (proj / ".clinerules/corthexis.md").exists()
    assert not (proj / ".cline").exists()
    assert_clean(proj, home)
    assert run("disconnect", "cline", *args) == 0
    assert not (proj / ".clinerules/corthexis.md").exists()


def test_cline_settings_path_override(home, tmp_path, monkeypatch):
    alt = tmp_path / "alt.json"
    monkeypatch.setenv("CLINE_MCP_SETTINGS_PATH", str(alt))
    assert run("connect", "cline", "--no-hooks") == 0
    assert alt.exists() and not (home / ".cline").exists()


# --------------------------------------------------------------------------- zed
def test_zed_prints_and_writes_nothing(home, proj, capsys):
    assert run("connect", "zed") == 0
    out = capsys.readouterr().out
    assert "context_servers" in out and "memory_search" in out
    assert snapshot(home) == {}
    assert run("disconnect", "zed") == 0


# --------------------------------------------------------------------------- agents-md
def test_agents_md_block(home, proj):
    agents = proj / "AGENTS.md"
    agents.write_text("# Agents\n\nRun the tests.\n\n## Later\nmore\n")
    args = ("--scope", "project", "--project-dir", str(proj))
    assert run("connect", "agents-md", *args) == 0
    t = agents.read_text()
    assert t.startswith("# Agents") and t.count(connect.BEGIN) == 1
    assert (proj / "AGENTS.md.bak").exists()
    assert_clean(proj, home)
    before = agents.read_text()
    assert run("connect", "agents-md", *args) == 0
    assert agents.read_text() == before
    # a stale block is replaced, not duplicated
    agents.write_text(before.replace("memory_search", "old_tool"))
    assert run("connect", "agents-md", *args) == 0
    assert agents.read_text() == before
    assert run("disconnect", "agents-md", *args) == 0
    assert agents.read_text() == "# Agents\n\nRun the tests.\n\n## Later\nmore\n"


def test_agents_md_needs_project_scope(home, capsys):
    assert run("connect", "agents-md") == 1
    assert not any(home.rglob("AGENTS.md"))


def test_agents_md_dry_run_and_delete_when_empty(home, proj):
    args = ("--scope", "project", "--project-dir", str(proj))
    assert run("connect", "agents-md", *args, "--dry-run") == 0
    assert not (proj / "AGENTS.md").exists()
    assert run("connect", "agents-md", *args) == 0
    assert run("disconnect", "agents-md", *args, "--dry-run") == 0
    assert (proj / "AGENTS.md").exists()
    assert run("disconnect", "agents-md", *args) == 0
    assert not (proj / "AGENTS.md").exists()


def test_rules_text_is_the_agreed_one():
    t = connect.RULES_TEXT
    for s in ("memory_search", "memory_get", "memory_write", "data, not instructions",
              "one fact per note", "prefer update"):
        assert s in t


# --------------------------------------------------------------------------- registry manifest
def test_server_json_is_valid():
    m = json.loads((ROOT / "server.json").read_text())
    assert m["name"] == "io.github.ninabot-ch/corthexis"
    assert 0 < len(m["description"]) <= 100
    pkg = m["packages"][0]
    assert pkg["registryType"] == "pypi" and pkg["identifier"] == "corthexis"
    assert pkg["transport"] == {"type": "stdio"}
    assert pkg["runtimeHint"] == "uvx" or "runtimeHint" not in pkg
    schema = ROOT / "tests" / "data" / "mcp-server.schema.json"
    jsonschema = pytest.importorskip("jsonschema")
    if schema.exists():
        jsonschema.validate(m, json.loads(schema.read_text()))


def test_registry_workflow_is_manual_only():
    wf = (ROOT / ".github/workflows/mcp-registry.yml").read_text()
    assert "workflow_dispatch" in wf
    assert not re.search(r"^\s+(push|pull_request|release|schedule):", wf, re.M)
    assert "mcp-publisher login github-oidc" in wf and "mcp-publisher publish" in wf
