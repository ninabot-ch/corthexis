"""The write path for agents: ``memory_write``.

The Markdown files of the notes folder remain THE source of truth; the index is rebuilt from
them. This module only adds a *safe* way for an agent to write one: it refuses, up front,
what ``corthexis.review`` would flag afterwards.

========================  =================================================================
What review.py finds       What write_note does
========================  =================================================================
two notes, one fact        ``create`` is refused when a note is already that close (same
                           threshold as the review, ``CORTHEXIS_REVIEW_DUP_COSINE``): the
                           candidates are returned, with the advice to ``update``/``append``
giant notes                warning above ``CORTHEXIS_REVIEW_GIANT_WORDS``, refusal above 2x
a key pasted in a note     refused (the review's own secret patterns)
broken YAML, bad names     name kebab-case, one-line description written as ``>-``, file =
                           name with "-" → "_" (``corthexis.notes``)
========================  =================================================================

Modes: ``create`` (new note), ``update`` (replace the body, keep the frontmatter; the
description changes only when one is given), ``append`` (add a dated section). The final path
is always inside the notes folder (no separator, no ``..``, no symlink out); the write is
atomic (temporary file + rename). Nothing is indexed here: the ``--watch`` indexer picks the
file up; ``reindex=True`` runs one pass right away.

Never raises for a refusal: the answer is a dict ``{ok, action, path, warnings, duplicates,
error}``; ``action`` is ``created | updated | appended | refused``, or ``would-…`` on a dry run.
"""
from __future__ import annotations

import datetime
import os
import tempfile
from pathlib import Path
from typing import Callable

from . import levels as _lv
from . import scope as _scope
from .contract import DEFAULT_PROJECT
from .normalize import dump_frontmatter
from .notes import SLUG_RE, filename_for, is_kebab, parse_note

MODES = ("create", "update", "append")
# types the corpus tools know: normalize.py (feedback/project), review.py and the dashboard
# (feedback, user, project, reference)
TYPES = ("project", "feedback", "user", "reference")
MAX_NAME = 80
MAX_DESCRIPTION = 300

# a finder returns the notes close to a text: [{"note_name", "cosine", "description"}]
Finder = Callable[[str, str], list]


def _refuse(error: str, **extra) -> dict:
    return {"ok": False, "action": "refused", "path": None, "warnings": [], "duplicates": [],
            "error": error, **extra}


def validate_name(name: str) -> str | None:
    """None when ``name`` is a valid note name, else the reason."""
    if not isinstance(name, str) or not name:
        return "name is empty"
    if len(name) > MAX_NAME:
        return f"name is longer than {MAX_NAME} characters"
    if "/" in name or "\\" in name or ".." in name or "\x00" in name:
        return "name must not contain a path separator or '..'"
    if not (is_kebab(name) and SLUG_RE.match(name)):
        return ("name must be kebab-case (lower case letters, digits, '-' and '.', starting "
                "with a letter or a digit, no '_'), e.g. 'deploy-runbook'")
    if name.endswith((".", "-")):
        return "name must not end with '-' or '.'"
    return None


def validate_description(desc: str) -> str | None:
    if not (desc or "").strip():
        return "description is empty"
    if "\n" in desc or "\r" in desc:
        return "description must be ONE line"
    if len(desc.strip()) > MAX_DESCRIPTION:
        return f"description is longer than {MAX_DESCRIPTION} characters: say it shorter"
    return None


def find_secret(text: str) -> str | None:
    """Label of the first obvious secret in ``text`` (never its value), else None. The review's
    own detector: what it would flag later is refused now."""
    from .review import SECRET_PATTERNS, _looks_random, _paired_secret
    for label, rx in SECRET_PATTERNS.items():
        for m in rx.finditer(text or ""):
            if _looks_random(m.group(0)) and _paired_secret(label, text):
                return label
    return None


def note_project() -> str:
    """The project of the notes folder (``CORTHEXIS_MEMORY_PROJECT``; one folder = one project)."""
    from .config import env
    return env("MEMORY_PROJECT", DEFAULT_PROJECT) or DEFAULT_PROJECT


def _default_finder(project: str, scope) -> Finder:
    """Near-duplicates through the running search (needs the store; may be unavailable)."""
    def find(name: str, text: str) -> list:
        from . import service
        caps = _scope.caps(scope) if scope is not None else None
        entry = _scope.entry(project, (caps or {}).get(project))
        rows = service.search(text, 8, projects=[entry])
        errs = [r["error"] for r in rows if "error" in r]
        if errs:
            raise RuntimeError(errs[0])
        return [r for r in rows if r.get("note_name")]
    return find


def _similar(finder: Finder, name: str, text: str, threshold: float,
             warnings: list[str]) -> list[dict]:
    try:
        rows = finder(name, text) or []
    except Exception as e:  # noqa: BLE001 — a store that is down must not block a file write
        warnings.append(f"duplicate check unavailable ({str(e)[:120]}): look with "
                        "memory_search before relying on this create")
        return []
    out: dict[str, dict] = {}
    degraded = False
    for r in rows:
        n, cos = r.get("note_name"), r.get("cosine")
        if not n or n == name:
            continue
        if cos is None:
            degraded = True
            continue
        if cos >= threshold and (n not in out or cos > out[n]["cosine"]):
            out[n] = {"note_name": n, "cosine": round(float(cos), 4),
                      "description": r.get("description") or ""}
    if degraded and not out:
        warnings.append("duplicate check ran keyword-only (no embedding): similarity unknown")
    return sorted(out.values(), key=lambda d: -d["cosine"])


def _write_dup_threshold(cfg) -> float:
    """CORTHEXIS_WRITE_DUP_COSINE, else an explicit review threshold, else the model's own
    (corthexis.calib: a search cosine and a centroid cosine are not on the same scale)."""
    from .calib import cosines
    from .config import env
    for var in ("WRITE_DUP_COSINE", "REVIEW_DUP_COSINE"):
        raw = env(var)
        if raw:
            try:
                return float(raw)
            except ValueError:
                pass
    return cosines().write_dup if cfg.dup_cosine == cosines().review_dup else cfg.dup_cosine


def _atomic_write(path: Path, text: str, *, exclusive: bool) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if exclusive:
            try:
                os.link(tmp, path)        # fails when the file appeared meanwhile
            except FileExistsError:
                raise
            except OSError:               # no hard links on this filesystem
                if path.exists():
                    raise FileExistsError(str(path)) from None
                os.replace(tmp, path)
                tmp = ""
        else:
            os.replace(tmp, path)
            tmp = ""
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _inside(mem_dir: Path, path: Path) -> bool:
    try:
        return path.parent.resolve() == mem_dir.resolve() and not path.is_symlink()
    except OSError:
        return False


def write_note(name: str, description: str = "", body: str = "", type: str = "project", *,
               mode: str = "create", project: str | None = None, dry_run: bool = False,
               force: bool = False, memory_dir: Path | str | None = None, scope="env",
               finder: Finder | None = None, reindex: bool = False,
               today: str | None = None) -> dict:
    """Create, update or append to a note. See the module docstring.

    ``scope``: the caller's project scope (``"env"`` = ``CORTHEXIS_RECALL_PROJECTS``,
    ``None`` = no scope); a note of another project, or above the clearance, is not writable.
    ``finder(name, text)``: near-duplicate lookup, default = the running search.
    """
    from .review import ReviewConfig
    from .service import memory_dir as _memory_dir
    from .service import scope as _service_scope

    if mode not in MODES:
        return _refuse(f"mode must be one of {', '.join(MODES)}")
    err = validate_name(name)
    if err:
        return _refuse(err)
    body = (body or "").replace("\r\n", "\n").strip()
    description = (description or "").strip()
    if mode == "create" or description:
        err = validate_description(description)
        if err:
            return _refuse(err)
    description = " ".join(description.split())
    if mode == "create" and type not in TYPES:
        return _refuse(f"type must be one of {', '.join(TYPES)}")
    if not body:
        return _refuse("body is empty")
    if body.startswith("---\n"):
        return _refuse("body must not start with a frontmatter block: it is written for you")

    mem = Path(memory_dir) if memory_dir is not None else _memory_dir()
    proj = note_project()
    if project is not None and project != proj:
        return _refuse(f"this memory folder is project '{proj}'; cannot write to '{project}'")
    sc = _service_scope() if scope == "env" else _scope.normalize(scope)
    if not _scope.allows(sc, proj):
        return _refuse(f"project '{proj}' is not writable in this scope")
    if not mem.is_dir():
        return _refuse(f"notes folder not found: {mem}")

    label = find_secret(description + "\n" + body)
    if label:
        return _refuse(f"the text contains what looks like a secret ({label}); a note is "
                       "injected into every session: keep secrets in a vault and name them")

    cfg = ReviewConfig.from_env()
    path = mem / filename_for(name)
    if not _inside(mem, path):
        return _refuse("the note's path would leave the notes folder")
    warnings: list[str] = []
    exists = path.exists() or (mem / f"{name}.md").exists()

    old = None
    if mode == "create":
        if exists:
            return _refuse(f"note '{name}' already exists: use mode='update' or 'append'",
                           existing=name)
    else:
        if not path.exists():
            return _refuse(f"note '{name}' does not exist: use mode='create' (search first)")
        old = parse_note(path.read_text(encoding="utf-8", errors="replace"), path.name)
        if not _scope.allows(sc, proj, _lv.of({"level": old.level})):
            return _refuse(f"note '{name}' is above the clearance of this scope")

    stamp = today or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    if mode == "append":
        new_body = f"{old.body}\n\n## {stamp}\n\n{body}" if old.body else f"## {stamp}\n\n{body}"
    else:
        new_body = body
    words = len(new_body.split())
    if words > 2 * cfg.giant_words and not force:
        return _refuse(f"the note would be {words} words (limit {2 * cfg.giant_words}): one "
                       "fact per note, split it", words=words)
    if words > cfg.giant_words:
        warnings.append(f"{words} words: above {cfg.giant_words}, the review flags it as a "
                        "giant note — split it")

    duplicates: list[dict] = []
    if mode == "create":
        text = f"{name.replace('-', ' ')}. {description}. {body[:2000]}"
        duplicates = _similar(finder or _default_finder(proj, sc), name, text,
                              _write_dup_threshold(cfg), warnings)
        if duplicates and not force:
            res = _refuse("a very close note already exists: " + ", ".join(
                f"{d['note_name']} ({d['cosine']})" for d in duplicates[:3]) +
                " — read it with memory_get and use mode='update' or 'append'; "
                "force=True only if it really is a different fact")
            res["duplicates"] = duplicates
            return res
        if duplicates:
            warnings.append("created despite close notes (force)")
        fm = {"name": name, "description": description, "metadata": {"type": type}}
    else:
        fm = dict(old.fm) if old.fm else {"name": name, "metadata": {"type": old.type}}
        fm["name"] = fm.get("name") or name
        fm["description"] = description or old.description
        if old.warnings:
            warnings.append("existing frontmatter was repaired: " + "; ".join(old.warnings))
        if not fm["description"]:
            return _refuse("the note has no description: give one")
    content = dump_frontmatter(fm) + "\n" + new_body + "\n"

    done = {"create": "created", "update": "updated", "append": "appended"}[mode]
    res = {"ok": True, "action": ("would-" + {"created": "create", "updated": "update",
                                              "appended": "append"}[done]) if dry_run else done,
           "path": str(path), "name": name, "words": words, "warnings": warnings,
           "duplicates": duplicates, "dry_run": dry_run}
    if dry_run:
        return res
    try:
        _atomic_write(path, content, exclusive=(mode == "create"))
    except FileExistsError:
        return _refuse(f"note '{name}' appeared meanwhile: use mode='update' or 'append'")
    except OSError as e:
        return _refuse(f"write failed: {e}")
    if reindex:
        res["reindexed"] = _reindex(mem, proj, warnings)
    return res


def _reindex(mem: Path, project: str, warnings: list[str]) -> bool:
    """One indexing pass now (otherwise the ``--watch`` indexer sees the file)."""
    try:
        from . import embed, service
        from .indexer import IndexConfig, IndexRunner
        cfg = IndexConfig.from_env(memory_dir=mem, project=project)
        rep = IndexRunner(service.get_store, embed.get, cfg).run_once()
        return rep is not None
    except Exception as e:  # noqa: BLE001
        warnings.append(f"reindex failed ({str(e)[:120]}); the indexer will pick the file up")
        return False


def main(argv: list[str] | None = None) -> int:
    """``corthexis write NAME --description … (--body-file F | stdin) [--mode …] [--dry-run]``"""
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(prog="corthexis write", description="Write a memory note.")
    ap.add_argument("name")
    ap.add_argument("--description", "-d", default="")
    ap.add_argument("--body-file", "-f", help="file with the body ('-' or absent: stdin)")
    ap.add_argument("--type", default="project", choices=TYPES)
    ap.add_argument("--mode", default="create", choices=MODES)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="write despite a close note / size")
    ap.add_argument("--reindex", action="store_true", help="index right away")
    a = ap.parse_args(argv)
    if a.body_file and a.body_file != "-":
        body = Path(a.body_file).read_text(encoding="utf-8")
    else:
        body = sys.stdin.read()
    res = write_note(a.name, a.description, body, a.type, mode=a.mode, dry_run=a.dry_run,
                     force=a.force, reindex=a.reindex)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
