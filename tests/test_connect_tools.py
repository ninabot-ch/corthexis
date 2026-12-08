"""connect codex / gemini, and the hook adapters for their events.
Temporary HOME/XDG/CODEX_HOME only."""
import io
import json
import os
import select
import shutil
import subprocess
import sys
import time

import pytest

from corthexis import connect, hook
from corthexis.cli import main as cli_main

CMD = ["/opt/pipx/bin/corthexis"]


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(h / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(h / ".local" / "share"))
    monkeypatch.setenv("CODEX_HOME", str(h / ".codex"))
    for v in ("CORTHEXIS_CONFIG_FILE", "CORTHEXIS_DATABASE_URL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(connect, "corthexis_command", lambda ctx: list(CMD))
    return h


def run(*argv):
    return cli_main(list(argv))


def cc(tool, *extra):
    return run("connect", tool, "--no-cli", *extra)


# --------------------------------------------------------------------------- codex
def test_codex_connect_writes_toml_and_hooks_keeping_the_rest(home):
    ch = home / ".codex"
    ch.mkdir()
    cfg = ch / "config.toml"
    cfg.write_text('model = "x"  # mine\n\n[mcp_servers.other]\ncommand = "o"\n\n'
                   '[projects."/p"]\ntrust_level = "trusted"\n')
    (ch / "hooks.json").write_text(json.dumps(
        {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo"}]}]}}))
    assert cc("codex") == 0
    import tomllib
    doc = tomllib.loads(cfg.read_text())
    assert doc["mcp_servers"]["corthexis"] == {"command": CMD[0], "args": ["mcp"]}
    assert doc["mcp_servers"]["other"] == {"command": "o"} and doc["model"] == "x"
    assert doc["projects"]["/p"]["trust_level"] == "trusted"
    assert "# mine" in cfg.read_text()
    assert (ch / "config.toml.bak").exists()
    hooks = json.loads((ch / "hooks.json").read_text())["hooks"]
    assert set(hooks) == {"Stop", "UserPromptSubmit", "SubagentStart"}
    cmd = hooks["SubagentStart"][0]["hooks"][0]["command"]
    assert cmd.endswith("run --client codex") and "token" not in cmd


def test_codex_idempotent_and_disconnect(home, capsys):
    ch = home / ".codex"
    ch.mkdir()
    (ch / "config.toml").write_text('[mcp_servers.other]\ncommand = "o"\n')
    assert cc("codex") == 0
    files = ("config.toml", "hooks.json")
    snap = [(ch / n).read_text() for n in files]
    assert cc("codex") == 0
    assert snap == [(ch / n).read_text() for n in files]
    assert "/hooks" in capsys.readouterr().out
    assert run("disconnect", "codex", "--no-cli") == 0
    import tomllib
    assert tomllib.loads((ch / "config.toml").read_text()) == {
        "mcp_servers": {"other": {"command": "o"}}}
    assert json.loads((ch / "hooks.json").read_text()) == {}
    assert run("disconnect", "codex", "--no-cli") == 0


def test_codex_refuses_foreign_and_invalid(home):
    ch = home / ".codex"
    ch.mkdir()
    cfg = ch / "config.toml"
    cfg.write_text('[mcp_servers.corthexis]\nurl = "https://x/mcp"\nbearer_token_env_var = "T"\n')
    assert cc("codex") == 1
    assert run("disconnect", "codex", "--no-cli") == 0
    assert "https://x/mcp" in cfg.read_text()
    cfg.write_text("[broken")
    assert cc("codex") == 1 and cfg.read_text() == "[broken"


def test_codex_dry_run(home, capsys):
    assert cc("codex", "--dry-run") == 0
    assert "[mcp_servers.corthexis]" in capsys.readouterr().out
    assert not (home / ".codex").exists()


def test_toml_remove_only_our_table():
    t = ('[a]\nx = 1\n[mcp_servers.corthexis]\ncommand = "c"\n[mcp_servers.corthexis.env]\n'
         'K = "v"\n[mcp_servers.keep]\ncommand = "k"\n')
    assert connect._toml_remove_server(t) == '[a]\nx = 1\n[mcp_servers.keep]\ncommand = "k"\n'


@pytest.mark.skipif(not shutil.which("codex"), reason="codex not installed")
def test_real_codex_reads_what_we_wrote(home, tmp_path):
    """The installed Codex CLI lists our MCP server and, through its app-server
    `hooks/list`, our two hooks (untrusted until the user approves them in /hooks)."""
    assert cc("codex") == 0
    env = {**os.environ, "CODEX_HOME": str(home / ".codex")}
    out = subprocess.run(["codex", "mcp", "get", "corthexis"], capture_output=True, text=True,
                         env=env, timeout=60).stdout
    assert f"command: {CMD[0]}" in out and "args: mcp" in out
    p = subprocess.Popen(["codex", "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env, cwd=tmp_path)

    def call(i, method, params):
        p.stdin.write(json.dumps({"id": i, "method": method, "params": params}) + "\n")
        p.stdin.flush()
        end = time.time() + 30
        while time.time() < end:
            if select.select([p.stdout], [], [], 1)[0]:
                m = json.loads(p.stdout.readline())
                if m.get("id") == i:
                    return m["result"]
    try:
        call(1, "initialize", {"clientInfo": {"name": "t", "version": "0"}})
        res = call(2, "hooks/list", {"cwds": [str(tmp_path)]})
    finally:
        p.kill()
    hooks = res["data"][0]["hooks"]
    assert sorted(h["eventName"] for h in hooks) == ["subagentStart", "userPromptSubmit"]
    assert all(h["command"].endswith("run --client codex") for h in hooks)
    assert all(h["trustStatus"] == "untrusted" for h in hooks)


# --------------------------------------------------------------------------- gemini
def test_gemini_connect_and_disconnect(home):
    gs = home / ".gemini" / "settings.json"
    gs.parent.mkdir()
    gs.write_text(json.dumps({"theme": "x", "mcpServers": {"o": {"command": "o"}}}))
    assert cc("gemini") == 0
    doc = json.loads(gs.read_text())
    assert doc["theme"] == "x" and doc["mcpServers"]["o"] == {"command": "o"}
    assert doc["mcpServers"]["corthexis"] == {"command": CMD[0], "args": ["mcp"]}
    h = doc["hooks"]["BeforeAgent"][0]["hooks"][0]
    assert h["type"] == "command" and h["command"].endswith("run --client gemini")
    assert "timeout" not in h
    before = gs.read_text()
    assert cc("gemini") == 0 and gs.read_text() == before
    assert run("disconnect", "gemini") == 0
    assert json.loads(gs.read_text()) == {"theme": "x", "mcpServers": {"o": {"command": "o"}}}


def test_list_marks_levels(capsys):
    run("connect", "--list")
    lines = {ln.split()[0]: ln for ln in capsys.readouterr().out.splitlines()}
    assert " auto " in lines["claude-code"] and " auto " in lines["codex"]
    assert "auto (experimental)" in lines["gemini"] and "guided" in lines["print"]


# --------------------------------------------------------------------------- hook adapters
def _recall_stub(monkeypatch, answer):
    seen = []

    def fake(raw):
        seen.append(json.loads(raw))
        if answer:
            sys.stdout.write(json.dumps(answer))
    monkeypatch.setattr(hook, "_recall", fake)
    return seen


def _hook_run(monkeypatch, capsys, client, event):
    monkeypatch.setattr(sys, "stdin", type("S", (), {"buffer": io.BytesIO(
        json.dumps(event).encode())})())
    assert hook.run(client) == 0
    return capsys.readouterr().out


UPS = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "N"},
       "suppressOutput": True}


def test_hook_gemini_before_agent(monkeypatch, capsys):
    seen = _recall_stub(monkeypatch, UPS)
    out = _hook_run(monkeypatch, capsys, "gemini", {
        "hook_event_name": "BeforeAgent", "session_id": "s", "prompt": "deploy?"})
    assert seen[0]["hook_event_name"] == "UserPromptSubmit" and seen[0]["prompt"] == "deploy?"
    assert json.loads(out)["hookSpecificOutput"] == {"hookEventName": "BeforeAgent",
                                                     "additionalContext": "N"}


def test_hook_codex_prompt_then_subagent(home, monkeypatch, capsys):
    seen = _recall_stub(monkeypatch, UPS)
    out = _hook_run(monkeypatch, capsys, "codex", {
        "hook_event_name": "UserPromptSubmit", "session_id": "s1", "prompt": "fix the deploy"})
    assert json.loads(out)["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    out = _hook_run(monkeypatch, capsys, "codex", {
        "hook_event_name": "SubagentStart", "session_id": "s1", "agent_id": "a9",
        "agent_type": "explorer"})
    assert seen[1]["prompt"] == "fix the deploy" and seen[1]["session_id"] == "s1:a9"
    assert json.loads(out)["hookSpecificOutput"]["hookEventName"] == "SubagentStart"


def test_hook_codex_subagent_without_known_prompt_is_silent(home, monkeypatch, capsys):
    seen = _recall_stub(monkeypatch, {"x": 1})
    out = _hook_run(monkeypatch, capsys, "codex", {
        "hook_event_name": "SubagentStart", "session_id": "unknown", "agent_id": "a"})
    assert out == "" and seen == []


def test_hook_claude_path_unchanged(monkeypatch, capsys):
    seen = _recall_stub(monkeypatch, UPS)
    ev = {"hook_event_name": "UserPromptSubmit", "session_id": "s", "prompt": "p"}
    out = _hook_run(monkeypatch, capsys, "claude", ev)
    assert seen[0] == ev and "UserPromptSubmit" in out
