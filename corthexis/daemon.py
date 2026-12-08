"""Warm local recall: ``corthexis recall-daemon``.

In the single-user install (SQLite + in-process embeddings) the recall hook has no service to
call: every message would start Python and load the ONNX model again (seconds). This daemon
keeps the ``Recaller`` and the embedder loaded and answers the hook over a Unix socket.
``corthexis hook run`` starts it by itself, detached, after its first (cold) recall — no
configuration. Disable with ``CORTHEXIS_DAEMON=0``.

* socket ``$XDG_RUNTIME_DIR/corthexis/recall.sock`` (else ``~/.cache/corthexis/``): folder
  0700, socket 0600 — only the user;
* protocol: one connection = one event. The client sends the raw hook event (JSON) and shuts
  down its write side; the daemon answers with what the recall would print (nothing for "no
  recall"), the same document as ``POST /api/recall/hook``, and closes. Format adaptation for
  Codex / Gemini stays in the hook;
* sees notes indexed meanwhile: the SQLite store reloads its cache when ``store_meta.version``
  changes, whichever process wrote;
* exits by itself after ``CORTHEXIS_DAEMON_IDLE`` seconds without a request (default 1800);
  one daemon at a time (a lock on the pidfile); log ``~/.local/state/corthexis/daemon.log``.

    corthexis recall-daemon [--idle SECONDS] [--stop] [--status]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import socketserver
import sys
import threading
import time

from . import hook as _hook

DEFAULT_IDLE_S = 1800.0
MAX_REQUEST = 1 << 20
PING = {"hook_event_name": "corthexis-daemon-ping"}


def idle_seconds() -> float:
    try:
        return float(os.environ.get("CORTHEXIS_DAEMON_IDLE", DEFAULT_IDLE_S))
    except ValueError:
        return DEFAULT_IDLE_S


def _log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, file=sys.stderr, flush=True)


def ping(path=None, timeout: float = 1.0) -> bool:
    """True when a daemon answers on the socket."""
    out = _hook.ask_daemon(json.dumps(PING).encode(), path or _hook.socket_path(), timeout)
    return out is not None and b"pong" in out


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        srv: Daemon = self.server  # type: ignore[assignment]
        conn = self.request
        conn.settimeout(10)
        try:
            chunks, size = [], 0
            while True:
                b = conn.recv(65536)
                if not b:
                    break
                chunks.append(b)
                size += len(b)
                if size > MAX_REQUEST:
                    return
            payload = json.loads(b"".join(chunks) or b"{}")
            if not isinstance(payload, dict):
                return
            if payload.get("hook_event_name") == PING["hook_event_name"]:
                conn.sendall(json.dumps({"pong": os.getpid()}).encode())
                return
            out = srv.answer(payload)
            if out:
                conn.sendall(json.dumps(out, ensure_ascii=False).encode("utf-8"))
        except Exception as e:  # noqa: BLE001 — an empty answer = "no recall", never a stuck turn
            _log(f"request failed: {e!r}")
        finally:
            srv.touch()


class Daemon(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, path: str, recaller, idle: float):
        self.recaller = recaller
        self.idle = idle
        self._last = time.monotonic()
        self._stop = threading.Event()
        old = os.umask(0o177)               # the socket is born 0600
        try:
            super().__init__(path, _Handler)
        finally:
            os.umask(old)
        os.chmod(path, 0o600)

    def answer(self, payload: dict) -> dict:
        from .recall import respond
        return respond(payload, lambda: self.recaller)

    def touch(self) -> None:
        self._last = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def serve(self) -> str:
        """Serve until idle or stopped; returns the reason."""
        self.timeout = 0.5
        while not self._stop.is_set():
            self.handle_request()
            if time.monotonic() - self._last > self.idle:
                return "idle"
        return "stopped"


_current: list[Daemon] = []     # the daemon of this process (run() may be called from a thread)


def stop_current() -> None:
    for d in list(_current):
        d.stop()


def _lock_pidfile(path):
    """The pidfile, locked for as long as this process lives (None = another daemon)."""
    import fcntl
    f = open(path, "a+")  # noqa: SIM115 — kept open: the lock lives with the descriptor
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    f.seek(0)
    f.truncate()
    f.write(f"{os.getpid()}\n")
    f.flush()
    return f


def run(idle: float | None = None, recaller=None) -> int:
    idle = idle_seconds() if idle is None else idle
    path = _hook.socket_path()
    pid = _hook.pid_path()
    _hook.ensure_runtime_dir()
    lock = _lock_pidfile(pid)
    if lock is None or ping(path):
        print("a recall daemon is already running", file=sys.stderr)
        return 1
    srv = None
    try:
        if recaller is None:                # warm up before listening: a client that finds
            from . import config  # noqa: F401  # the socket gets an answer, not a wait
            from .recall import default_recaller
            recaller = default_recaller()
            with contextlib.suppress(Exception):
                recaller.embedder.embed_query("warm up")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)                 # a stale socket (the lock proves nobody owns it)
        srv = Daemon(str(path), recaller, idle)
        _current.append(srv)
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda *_: srv.stop())
        _log(f"recall daemon up (pid {os.getpid()}, idle {idle:.0f} s, {path})")
        reason = srv.serve()
        _log(f"recall daemon exits ({reason})")
        return 0
    finally:
        if srv is not None:
            srv.server_close()
            _current.remove(srv)
        with contextlib.suppress(OSError):
            os.unlink(path)
        with contextlib.suppress(OSError):
            os.unlink(pid)
        lock.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="corthexis recall-daemon", description=__doc__.split("\n\n")[0])
    ap.add_argument("--idle", type=float, help="exit after this many idle seconds "
                    "(default CORTHEXIS_DAEMON_IDLE or 1800)")
    ap.add_argument("--stop", action="store_true", help="stop the running daemon")
    ap.add_argument("--status", action="store_true", help="say whether a daemon answers")
    a = ap.parse_args(argv)
    if a.status:
        up = ping()
        print(f"recall daemon {'running' if up else 'not running'} ({_hook.socket_path()})")
        return 0 if up else 1
    if a.stop:
        try:
            os.kill(int(_hook.pid_path().read_text().strip()), signal.SIGTERM)
            print("stop requested")
            return 0
        except (OSError, ValueError):
            print("no recall daemon running", file=sys.stderr)
            return 1
    return run(a.idle)


if __name__ == "__main__":
    raise SystemExit(main())
