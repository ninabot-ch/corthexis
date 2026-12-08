"""``corthexis init [NOTES_DIR]`` — single-user local setup: no Docker, no Postgres, no token.

Writes ``~/.config/corthexis/config.env`` (``$XDG_CONFIG_HOME``), which every ``corthexis``
command and the recall hook read when the variables are not already set in the environment:

- ``CORTHEXIS_MEMORY_DIR``   the notes folder (absolute path, created if missing)
- ``CORTHEXIS_DATABASE_URL`` ``sqlite:///…/index.db`` under ``$XDG_DATA_HOME/corthexis``
- ``CORTHEXIS_MEMORY_PROFILE=local`` + ``CORTHEXIS_LOCAL_MODEL`` — embeddings in this
  process (fastembed), a model under an open licence. No server, no licence question.

An existing config.env is never replaced without ``--force``.
"""
from __future__ import annotations

import argparse
import os
import stat
import sys
from pathlib import Path

from . import config

# Model name → (fastembed model, licence). Both are multilingual.
MODELS = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "Apache-2.0"),
    "e5-small": ("intfloat/multilingual-e5-small", "MIT"),
    "e5-large": ("intfloat/multilingual-e5-large", "MIT"),
}
DEFAULT_MODEL = "e5-small"
DEFAULT_NOTES = "~/corthexis-notes"

EXAMPLE_NOTE = """---
name: welcome-to-corthexis
description: >-
  Example note created by corthexis init. One fact per note; this description is what
  recall shows first. Delete or replace this note.
metadata:
  type: reference
---

A note is a markdown file with a short front matter (name, description) and a body.
Write one fact per file, and say why it matters. CortHeXis indexes this folder
(`corthexis index`) and puts the relevant notes in front of your agent at every message.
"""


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(base) / "corthexis"


def render(notes: Path, db: Path, model_key: str) -> str:
    model, licence = MODELS[model_key]
    return "\n".join([
        "# Written by `corthexis init` (single-user local mode).",
        "# Variables already set in the environment take priority over this file.",
        f"CORTHEXIS_MEMORY_DIR={notes}",
        f"CORTHEXIS_DATABASE_URL=sqlite:///{db}",
        f"CORTHEXIS_DATA_DIR={data_dir()}",
        "# Embeddings run in this process (fastembed; the model is downloaded on first use).",
        f"# {model} is {licence}-licensed: no licence question.",
        "CORTHEXIS_MEMORY_PROFILE=local",
        f"CORTHEXIS_LOCAL_MODEL={model}",
        "# Your notes are indexed as they are: never renamed, no MEMORY.md written.",
        "CORTHEXIS_NORMALIZE=false",
        "CORTHEXIS_WRITE_INDEX=false",
        "",
    ])


def init(notes_dir: str | None = None, *, force: bool = False, model: str = DEFAULT_MODEL,
         example: bool = True, out=None) -> int:
    out = out or sys.stdout
    if model not in MODELS:
        print(f"unknown model {model!r}: expected one of {', '.join(MODELS)}", file=sys.stderr)
        return 2
    target = config.config_file()
    if target.exists() and not force:
        print(f"{target} already exists; nothing changed (use --force to replace it).",
              file=sys.stderr)
        return 1
    notes = Path(notes_dir or os.environ.get("CORTHEXIS_MEMORY_DIR") or DEFAULT_NOTES)
    notes = notes.expanduser().resolve()
    created = not notes.exists()
    notes.mkdir(parents=True, exist_ok=True)
    wrote_example = False
    if example and not any(notes.iterdir()):
        (notes / "welcome_to_corthexis.md").write_text(EXAMPLE_NOTE, encoding="utf-8")
        wrote_example = True
    db = data_dir() / "index.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(render(notes, db, model), encoding="utf-8")
    os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    os.replace(tmp, target)
    print(f"wrote {target} (mode 600)", file=out)
    print(f"  notes folder  {notes}" + (" (created)" if created else ""), file=out)
    if wrote_example:
        print("                one example note added to the empty folder", file=out)
    print(f"  index         sqlite:///{db}", file=out)
    print(f"  embeddings    in process, {MODELS[model][0]} ({MODELS[model][1]})", file=out)
    print("\nnext:\n  corthexis index                  # build the index of your notes\n"
          "  corthexis connect claude-code    # MCP server + recall hook for Claude Code\n"
          "  corthexis connect --list         # other tools", file=out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="corthexis init", description=__doc__.split("\n\n")[0])
    ap.add_argument("notes_dir", nargs="?", help=f"notes folder (default {DEFAULT_NOTES})")
    ap.add_argument("--force", action="store_true", help="replace an existing config.env")
    ap.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL,
                    help="embedding model: e5-small (MIT, 470 MB, default), e5-large (MIT, "
                         "2.2 GB, best recall, slower on CPU) or minilm (Apache-2.0, 220 MB)")
    ap.add_argument("--no-example", action="store_true", help="no example note in an empty folder")
    a = ap.parse_args(argv)
    return init(a.notes_dir, force=a.force, model=a.model, example=not a.no_example)


if __name__ == "__main__":
    raise SystemExit(main())
