"""Test isolation shared by every test module."""
import pytest


@pytest.fixture(autouse=True)
def _no_real_recall_daemon(tmp_path_factory, monkeypatch):
    """A hook run inside a test must never start (or talk to) a real recall daemon in the
    user's runtime folder: the daemon tests opt back in with their own folder."""
    monkeypatch.setenv("CORTHEXIS_DAEMON", "0")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path_factory.mktemp("runtime")))
