"""Environment configuration: ``CORTHEXIS_<NAME>``, then ``SOKKAN_<NAME>`` (compatibility)."""
from __future__ import annotations

import os
from pathlib import Path

PREFIXES = ("CORTHEXIS_", "SOKKAN_")


def env(name: str, default: str | None = None) -> str | None:
    for prefix in PREFIXES:
        value = os.environ.get(prefix + name)
        if value not in (None, ""):
            return value
    return default


def env_int(name: str, default: int) -> int:
    raw = env(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


def env_bool(name: str, default: bool) -> bool:
    raw = env(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def env_list(name: str, sep: str = ",") -> list[str]:
    raw = env(name) or ""
    return [x.strip() for x in raw.split(sep) if x.strip()]




# Single-user install: `corthexis init` writes ~/.config/corthexis/config.env (KEY=VALUE).
# Variables already set in the environment win; this file only fills the gaps.
def config_file() -> Path:
    explicit = os.environ.get("CORTHEXIS_CONFIG_FILE")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return Path(base) / "corthexis" / "config.env"


def parse_env_file(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key] = value
    return out


def load_env_file(path: Path | None = None) -> list[str]:
    """Fill os.environ from the config file without overriding anything already set.
    Returns the names it set. A missing or unreadable file is not an error."""
    try:
        values = parse_env_file((path or config_file()).read_text(encoding="utf-8"))
    except OSError:
        return []
    set_names = []
    for k, v in values.items():
        if os.environ.get(k) in (None, ""):
            os.environ[k] = v
            set_names.append(k)
    return set_names


load_env_file()

# CortHeXis 1.x names, still read: CORTHEXIS_NOTES_DIR is the notes folder.
if os.environ.get("CORTHEXIS_NOTES_DIR") and not os.environ.get("CORTHEXIS_MEMORY_DIR"):
    os.environ["CORTHEXIS_MEMORY_DIR"] = os.environ["CORTHEXIS_NOTES_DIR"]
