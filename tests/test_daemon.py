"""The local recall daemon and the hook's use of it — fake store and embedder, no fastembed."""
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
from test_recall import FakeStore, H, recaller

from corthexis import daemon, hook
from corthexis import recall as R


@pytest.fixture
def rt(monkeypatch):
    d = tempfile.mkdtemp(prefix="cx")          # short: a Unix socket path is limited to ~108 bytes
    monkeypatch.setenv("XDG_RUNTIME_DIR", d)
    monkeypatch.setenv("XDG_STATE_HOME", d + "/state")
    monkeypatch.delenv("CORTHEXIS_DAEMON", raising=False)
    monkeypatch.delenv("CORTHEXIS_RECALL_PROJECTS", raising=False)
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


def start(rc, idle=60.0):
    t = threading.Thread(target=daemon.run, kwargs={"idle": idle, "recaller": rc}, daemon=True)
    t.start()
    for _ in range(100):
        if daemon.ping():
            return t
        time.sleep(0.05)
    raise AssertionError("daemon did not come up")


EVENT = {"hook_event_name": "UserPromptSubmit", "session_id": "s",
         "prompt": "how do we deploy the staging billing api"}


def store():
    return FakeStore([H("a-note", 0.9), H("b-note", 0.8)])


def test_socket_answer_equals_in_process_output(rt):
    ref = R.respond(EVENT, lambda: recaller(store(), threshold=0.5))
    assert ref
    t = start(recaller(store(), threshold=0.5))
    try:
        out = hook.ask_daemon(json.dumps(EVENT).encode())
        assert json.loads(out) == ref
        # no recall to add: empty answer
        assert hook.ask_daemon(json.dumps({**EVENT, "prompt": "/compact"}).encode()) == b""
    finally:
        daemon.stop_current()
        t.join(5)
    assert not hook.socket_path().exists() and not hook.pid_path().exists()


def test_several_clients_in_parallel(rt):
    st = FakeStore([H("a-note", 0.9)])
    t = start(recaller(st, threshold=0.5))
    outs = []

    def one(i):
        outs.append(hook.ask_daemon(json.dumps({**EVENT, "session_id": f"s{i}"}).encode()))
    ths = [threading.Thread(target=one, args=(i,)) for i in range(8)]
    [x.start() for x in ths]
    [x.join(10) for x in ths]
    assert len(outs) == 8 and all(b"a-note" in o for o in outs)
    daemon.stop_current()
    t.join(5)


def test_permissions_and_second_daemon_refused(rt):
    t = start(recaller(store(), threshold=0.5))
    try:
        assert stat.S_IMODE(os.stat(hook.runtime_dir()).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(hook.socket_path()).st_mode) == 0o600
        assert daemon.run(idle=5, recaller=recaller(store())) == 1
        assert daemon.ping()                      # the first one is untouched
    finally:
        daemon.stop_current()
        t.join(5)


def test_idle_exit(rt):
    t = start(recaller(store(), threshold=0.5), idle=0.6)
    t.join(8)
    assert not t.is_alive()
    assert not hook.socket_path().exists()


def test_stale_socket_is_replaced(rt):
    hook.ensure_runtime_dir()
    hook.socket_path().write_text("stale")
    t = start(recaller(store(), threshold=0.5))
    daemon.stop_current()
    t.join(5)


# --------------------------------------------------------------------------- the hook
@pytest.fixture
def local(rt, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CORTHEXIS_DATABASE_URL", "sqlite:///x.db")
    monkeypatch.setattr(hook, "via_api", lambda raw, cfg: False)
    monkeypatch.setenv("CORTHEXIS_CONFIG_FILE", str(tmp_path / "none.env"))


def test_hook_without_daemon_recalls_in_process_and_spawns(local, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(R, "main", lambda stdin=None, stdout=None: calls.append(stdin.read()) or 0)
    popen = []
    monkeypatch.setattr(hook.subprocess, "Popen", lambda *a, **k: popen.append((a, k)))
    hook._recall(json.dumps(EVENT).encode())
    assert len(calls) == 1
    (args, kw), = popen
    assert args[0][-2:] == ["-m", "corthexis.daemon"]
    assert kw["start_new_session"] is True
    assert str(hook.log_path().parent) in os.fspath(hook.log_path()) and hook.log_path().parent.is_dir()


def test_hook_uses_the_daemon_when_up(local, rt, monkeypatch, capsys):
    t = start(recaller(store(), threshold=0.5))
    monkeypatch.setattr(R, "main", lambda *a, **k: pytest.fail("in-process recall"))
    monkeypatch.setattr(hook.subprocess, "Popen", lambda *a, **k: pytest.fail("spawned"))
    try:
        hook._recall(json.dumps(EVENT).encode())
        assert "a-note" in capsys.readouterr().out
    finally:
        daemon.stop_current()
        t.join(5)


def test_hook_client_format_goes_through_the_daemon(local, rt, monkeypatch, capsys):
    t = start(recaller(store(), threshold=0.5))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(
        {**EVENT, "hook_event_name": "BeforeAgent"}).encode())))
    try:
        assert hook.run("gemini") == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["hookSpecificOutput"]["hookEventName"] == "BeforeAgent"
    finally:
        daemon.stop_current()
        t.join(5)


def test_daemon_off_or_service_configured(local, monkeypatch):
    monkeypatch.setenv("CORTHEXIS_DAEMON", "0")
    monkeypatch.setattr(R, "main", lambda *a, **k: 0)
    monkeypatch.setattr(hook.subprocess, "Popen", lambda *a, **k: pytest.fail("spawned"))
    monkeypatch.setattr(hook, "ask_daemon", lambda *a, **k: pytest.fail("asked"))
    hook._recall(b"{}")
    # a configured service wins: no daemon at all
    monkeypatch.setenv("CORTHEXIS_DAEMON", "1")
    monkeypatch.setattr(hook, "via_api", lambda raw, cfg: True)
    hook._recall(b"{}")


def test_spawn_skipped_while_a_daemon_holds_the_lock(local, rt, monkeypatch):
    t = start(recaller(store(), threshold=0.5))
    monkeypatch.setattr(hook.subprocess, "Popen", lambda *a, **k: pytest.fail("spawned"))
    try:
        hook.spawn_daemon()
    finally:
        daemon.stop_current()
        t.join(5)


def test_long_runtime_dir_falls_back_to_a_short_private_one(monkeypatch, tmp_path):
    long = tmp_path / ("x" * 90)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(long))
    d = hook.ensure_runtime_dir()
    try:
        assert len(str(hook.socket_path())) < 100 and d != long / "corthexis"
        assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    finally:
        shutil.rmtree(d, ignore_errors=True)
