"""corthexis init / connect / disconnect / config.env — always with a temporary HOME and XDG
folders: no file of the real user is read or written."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from corthexis import config, connect, embed, hook
from corthexis.cli import main as cli_main


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(h / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(h / ".local" / "share"))
    for v in ("CLAUDE_CONFIG_DIR", "CORTHEXIS_CONFIG_FILE", "CORTHEXIS_DATABASE_URL",
              "CORTHEXIS_MEMORY_DIR", "CORTHEXIS_MEMORY_PROFILE", "CORTHEXIS_LOCAL_MODEL"):
        monkeypatch.delenv(v, raising=False)
    return h


def run(*argv):
    return cli_main(list(argv))


# --------------------------------------------------------------------------- init
def test_init_writes_config(home, capsys):
    notes = home / "notes"
    assert run("init", str(notes)) == 0
    cfg = home / ".config" / "corthexis" / "config.env"
    assert (cfg.stat().st_mode & 0o777) == 0o600
    vals = config.parse_env_file(cfg.read_text())
    assert vals["CORTHEXIS_MEMORY_DIR"] == str(notes)
    assert vals["CORTHEXIS_DATABASE_URL"] == f"sqlite:///{home}/.local/share/corthexis/index.db"
    assert vals["CORTHEXIS_MEMORY_PROFILE"] == "local"
    assert "gemma" not in cfg.read_text().lower()
    assert (notes / "welcome_to_corthexis.md").exists()      # empty folder: one example
    out = capsys.readouterr().out
    assert "corthexis index" in out and "corthexis connect claude-code" in out


def test_init_does_not_replace_without_force(home, capsys):
    assert run("init", str(home / "n")) == 0
    cfg = home / ".config" / "corthexis" / "config.env"
    cfg.write_text("CORTHEXIS_MEMORY_DIR=/mine\n")
    assert run("init", str(home / "n2")) == 1
    assert cfg.read_text() == "CORTHEXIS_MEMORY_DIR=/mine\n"
    assert not (home / "n2").exists()
    assert run("init", str(home / "n2"), "--force") == 0
    assert str(home / "n2") in cfg.read_text()


def test_init_keeps_existing_notes_untouched(home):
    notes = home / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("x")
    assert run("init", str(notes)) == 0
    assert sorted(p.name for p in notes.iterdir()) == ["a.md"]


def test_init_e5_model(home):
    assert run("init", str(home / "n"), "--model", "e5-large") == 0
    cfg = (home / ".config" / "corthexis" / "config.env").read_text()
    assert "CORTHEXIS_LOCAL_MODEL=intfloat/multilingual-e5-large" in cfg


# --------------------------------------------------------------------------- config.env
def test_env_file_fills_gaps_and_env_wins(tmp_path, monkeypatch):
    f = tmp_path / "c.env"
    f.write_text("# c\nexport CORTHEXIS_A_TEST='from file'\nCORTHEXIS_B_TEST=file\nbad line\n")
    monkeypatch.setenv("CORTHEXIS_B_TEST", "env")
    monkeypatch.delenv("CORTHEXIS_A_TEST", raising=False)
    try:
        assert config.load_env_file(f) == ["CORTHEXIS_A_TEST"]
        assert os.environ["CORTHEXIS_A_TEST"] == "from file"
        assert os.environ["CORTHEXIS_B_TEST"] == "env"
    finally:
        os.environ.pop("CORTHEXIS_A_TEST", None)


def test_missing_env_file_is_fine(tmp_path):
    assert config.load_env_file(tmp_path / "nope.env") == []


def test_config_loaded_at_import_by_a_fresh_process(home):
    run("init", str(home / "notes"))
    out = subprocess.run(
        [sys.executable, "-c",
         "import os, corthexis.config; print(os.environ['CORTHEXIS_DATABASE_URL'])"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(
            Path(__file__).resolve().parent.parent)})
    assert out.stdout.strip().startswith("sqlite:///"), out.stderr


# --------------------------------------------------------------------------- embed profile
def test_local_profile_is_in_process_fastembed(monkeypatch):
    monkeypatch.setenv("CORTHEXIS_MEMORY_PROFILE", "local")
    embed.reset()
    e = embed.get()
    assert isinstance(e, embed.LegacyEmbedder) and e.ml_url is None
    assert embed.current_profile() == "legacy"
    assert e.identity().startswith("fastembed:paraphrase-multilingual-minilm")
    assert (e.query_prefix, e.doc_prefix) == ("", "")
    embed.reset()


def test_local_e5_gets_task_prefixes(monkeypatch):
    monkeypatch.setenv("CORTHEXIS_MEMORY_PROFILE", "local")
    monkeypatch.setenv("CORTHEXIS_LOCAL_MODEL", "intfloat/multilingual-e5-large")
    seen = []

    class Fake:
        def embed(self, texts, batch_size=None):
            seen.extend(texts)
            return ([3.0, 4.0] for _ in texts)

    embed.reset()
    e = embed.get()
    monkeypatch.setattr(e, "_fastembed", lambda: Fake())
    assert e.identity() == "fastembed:multilingual-e5-large"
    assert e.embed_docs(["a"]) == [[0.6, 0.8]]
    assert e.embed_query("q") == [0.6, 0.8]
    assert seen == ["passage: a", "query: q"]
    embed.reset()


# --------------------------------------------------------------------------- connect
CMD = ["/opt/pipx/bin/corthexis"]


@pytest.fixture
def pinned(monkeypatch):
    monkeypatch.setattr(connect, "corthexis_command", lambda ctx: list(CMD))


def cc(*extra, tool="claude-code"):
    return run("connect", tool, "--no-cli", *extra)


def test_list(capsys):
    assert run("connect", "--list") == 0
    out = capsys.readouterr().out
    assert "claude-code" in out and "auto" in out and "print" in out and "guided" in out


def test_connect_user_writes_mcp_and_hooks(home, pinned):
    cj = home / ".claude.json"
    cj.write_text(json.dumps({"numStartups": 3, "mcpServers": {"other": {"command": "x"}}}))
    assert cc() == 0
    doc = json.loads(cj.read_text())
    assert doc["numStartups"] == 3 and doc["mcpServers"]["other"] == {"command": "x"}
    assert doc["mcpServers"]["corthexis"] == {
        "type": "stdio", "command": CMD[0], "args": ["mcp"], "env": {}}
    assert (home / ".claude.json.bak").exists()
    st = json.loads((home / ".claude" / "settings.json").read_text())
    cmds = [h["command"] for ev in st["hooks"].values() for g in ev for h in g["hooks"]]
    assert len(cmds) == 2 and all("hook.py" in c and c.endswith(" run") for c in cmds)
    assert "token" not in cj.read_text().lower() + json.dumps(st).lower()


def test_connect_is_idempotent(home, pinned, capsys):
    assert cc() == 0
    cj, st = home / ".claude.json", home / ".claude" / "settings.json"
    before = (cj.read_text(), st.read_text())
    (home / ".claude.json.bak").unlink(missing_ok=True)
    capsys.readouterr()
    assert cc() == 0
    assert (cj.read_text(), st.read_text()) == before
    assert not (home / ".claude.json.bak").exists()      # nothing changed, nothing backed up
    assert "already in place" in capsys.readouterr().out


def test_disconnect_removes_only_ours(home, pinned):
    st = home / ".claude" / "settings.json"
    st.parent.mkdir()
    foreign = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo bye"}]}]},
               "theme": "dark"}
    st.write_text(json.dumps(foreign))
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
    assert cc() == 0
    assert run("disconnect", "claude-code", "--no-cli") == 0
    assert json.loads(st.read_text()) == foreign
    assert json.loads((home / ".claude.json").read_text()) == {
        "mcpServers": {"other": {"command": "x"}}}
    assert run("disconnect", "claude-code", "--no-cli") == 0     # idempotent


def test_disconnect_leaves_a_server_it_did_not_write(home, pinned, capsys):
    team = {"mcpServers": {"corthexis": {"type": "http", "url": "https://mem.example/mcp"}}}
    (home / ".claude.json").write_text(json.dumps(team))
    assert run("disconnect", "claude-code", "--no-cli") == 0
    assert json.loads((home / ".claude.json").read_text()) == team
    assert "left alone" in capsys.readouterr().out


def test_connect_refuses_to_overwrite_foreign_entry(home, pinned):
    team = {"mcpServers": {"corthexis": {"type": "http", "url": "https://mem.example/mcp"}}}
    (home / ".claude.json").write_text(json.dumps(team))
    assert cc() == 1
    assert json.loads((home / ".claude.json").read_text()) == team
    assert cc("--force") == 0
    assert json.loads((home / ".claude.json").read_text())["mcpServers"]["corthexis"][
        "type"] == "stdio"


def test_connect_updates_a_stale_own_entry(home, pinned):
    old = {"mcpServers": {"corthexis": {"type": "stdio", "command": "/old/corthexis",
                                        "args": ["mcp"], "env": {}}}}
    (home / ".claude.json").write_text(json.dumps(old))
    assert cc("--no-hooks") == 0
    assert json.loads((home / ".claude.json").read_text())["mcpServers"]["corthexis"][
        "command"] == CMD[0]
    assert not (home / ".claude").exists()


def test_dry_run_changes_nothing_and_shows_diff(home, pinned, capsys):
    (home / ".claude.json").write_text("{}\n")
    assert cc("--dry-run") == 0
    out = capsys.readouterr().out
    assert "+++" in out and "mcpServers" in out and "dry run" in out
    assert (home / ".claude.json").read_text() == "{}\n"
    assert not (home / ".claude" / "settings.json").exists()
    assert not (home / ".claude.json.bak").exists()


def test_invalid_json_is_not_touched(home, pinned, capsys):
    (home / ".claude.json").write_text("{not json")
    assert cc() == 1
    assert (home / ".claude.json").read_text() == "{not json"
    assert "not valid JSON" in capsys.readouterr().err


def test_project_scope_writes_project_files_only(home, pinned, tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    assert cc("--scope", "project", "--project-dir", str(proj)) == 0
    mcp = json.loads((proj / ".mcp.json").read_text())
    assert mcp["mcpServers"]["corthexis"]["args"] == ["mcp"]
    assert (proj / ".claude" / "settings.json").exists()
    assert not (home / ".claude.json").exists() and not (home / ".claude").exists()
    assert run("disconnect", "claude-code", "--no-cli", "--scope", "project",
               "--project-dir", str(proj)) == 0
    assert json.loads((proj / ".mcp.json").read_text()) == {}


def test_uses_claude_cli_when_present(home, pinned, monkeypatch, capsys):
    monkeypatch.setattr(connect.shutil, "which", lambda n: "/usr/bin/claude")
    assert run("connect", "claude-code", "--no-hooks", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "/usr/bin/claude mcp add -s user corthexis -- /opt/pipx/bin/corthexis mcp" in out
    assert not (home / ".claude.json").exists()


def test_print_connector(pinned, capsys, home):
    assert run("connect", "print") == 0
    block = capsys.readouterr().out
    doc = json.loads(block[block.index("{"):block.rindex("}") + 1])
    assert doc["mcpServers"]["corthexis"]["args"] == ["mcp"]
    assert list(home.iterdir()) == []


def test_unknown_tool(capsys):
    assert run("connect", "nope") == 2


# --------------------------------------------------------------------------- hook, local mode
def test_hook_run_loads_config_env_for_in_process_recall(home, tmp_path):
    """No service, no token: the hook script finds the database in config.env and recalls
    in process (here the recall itself is stubbed by a failing store: it must exit 0)."""
    run("init", str(home / "notes"))
    event = json.dumps({"hook_event_name": "UserPromptSubmit", "session_id": "t",
                        "prompt": "how do we deploy?"})
    env = {k: v for k, v in os.environ.items() if not k.startswith("CORTHEXIS_")}
    env["CORTHEXIS_RECALL_DEBUG"] = "1"
    env["CORTHEXIS_DAEMON"] = "0"      # this test is about config.env, not the daemon
    script = Path(hook.__file__)
    r = subprocess.run([sys.executable, str(script), "run"], input=event, text=True,
                       capture_output=True, env=env, timeout=60)
    assert r.returncode == 0
    assert "no token configured" in r.stderr
    assert "in-process recall unavailable" not in r.stderr    # config.env was read
