# CortHeXis

<!-- mcp-name: io.github.ninabot-ch/corthexis -->

**A memory for AI agents that reads itself back.**

Your agents forget between sessions, and they do not fail loudly when they do: they just
know less, and you blame the model. CortHeXis keeps a folder of short notes — one fact
each, plain markdown you own — and puts the right ones in front of the agent **at every
message**, in any language. Then it does the part nobody does: every hour it **re-reads
the whole memory** and tells you what went wrong — a server no session can reach, links
to notes that no longer exist, a fact corrected in one place and not the other, a project
still "in progress" two months later, a key pasted into a note — and proposes the repair,
which is only written once you approve it.

- **Recall at every turn.** A hook adds the relevant notes to each message, and to every
  sub-agent's prompt (a sub-agent otherwise starts with no memory at all). Over MCP, agents
  can also search (`memory_search`) and read (`memory_get`) on their own.
- **Hybrid, cross-lingual search.** Meaning and keywords together; a French question finds
  an English note. Every result carries its age and where that date comes from.
- **A memory that checks itself.** Health score, findings with their remedy, history,
  daily digest to your webhook, repairs with a diff and an approval.
- **Measured, on your notes.** A recall bench built from your own questions and sessions,
  with every run kept and regressions flagged — and a [public bench](bench/README.md) on the
  demo corpus that anyone can rerun.
- **Yours.** Apache-2.0, self-hosted, no account. The notes are files; the index is
  derived from them and can be rebuilt at any time.

Built by [Ninabot](https://ninabot.ch) · [corthexis.com](https://corthexis.com) ·
live demo on a fictional corpus: [demo.corthexis.com](https://demo.corthexis.com)

![The CortHeXis dashboard: the graph of the notes, recall, health](docs/img/dashboard.jpg)

---

## Quick start (local, no Docker)

One user, one machine: no Docker, no Postgres, no token.

```bash
pipx install "corthexis[local] @ git+https://github.com/ninabot-ch/corthexis"
corthexis init ~/notes               # config, SQLite index, local embeddings
corthexis index                      # index the notes
corthexis connect claude-code        # MCP server + recall hook, user scope
```

`corthexis init` writes `~/.config/corthexis/config.env` (`$XDG_CONFIG_HOME`, mode 600):
the notes folder, `CORTHEXIS_DATABASE_URL=sqlite:///…/index.db` under
`~/.local/share/corthexis/` (`$XDG_DATA_HOME`), and an embedding profile that runs **in the
process** ([fastembed](https://github.com/qdrant/fastembed)): no model server, and a model
under an open licence — `multilingual-e5-small` (MIT, ~470 MB) by default,
`--model e5-large` (MIT, 2.2 GB, the best recall) or `--model minilm` (Apache-2.0, 220 MB).
Recall bench on SQLite, 12 questions asked 3 ways, 48 unrelated prompts (2026-12-08): e5-large
11/12 notes injected with 8 % of unrelated prompts recalling something, e5-small 8/12 and 8 %,
MiniLM 6/12 and 0 % (`python -m corthexis.bench_recall`; thresholds in `corthexis/recall.py`). No
licence question at first run (the Gemma terms only concern the server install). Your notes
are indexed as they are: not renamed, no `MEMORY.md` written. Environment variables win over
this file; `init` never replaces an existing `config.env` without `--force`.

`corthexis connect` is idempotent, removes only what it wrote, copies a file to `<file>.bak`
before rewriting it, never writes a token, and `--dry-run` shows the diff. Undo:
`corthexis disconnect claude-code`. In this mode there is no service, so the recall hook does it itself: the first message of a
session recalls in the hook process (it loads the model: about 2.3 s with `e5-small` on a 16-core
host; slower on a laptop) and starts a small background
daemon, `corthexis recall-daemon`. The next messages ask the daemon over a Unix socket
(`$XDG_RUNTIME_DIR/corthexis/recall.sock`, folder 0700, socket 0600: only you) and get their
recall in about 0.08 s, end to end. Nothing to configure: the daemon sees notes you index
meanwhile, exits by itself after 30 minutes without a message (`CORTHEXIS_DAEMON_IDLE`, in
seconds), logs to `~/.local/state/corthexis/daemon.log`, and any problem falls back to the
in-process recall. `corthexis recall-daemon --status|--stop`; `CORTHEXIS_DAEMON=0` turns it
off. A configured service (`CORTHEXIS_URL` + token) always takes priority.

| Tool | `corthexis connect …` | Level | Recall at every message | Status |
|---|---|---|---|---|
| Claude Code | `claude-code` | auto | `UserPromptSubmit`, sub-agents via `PreToolUse` | the reference |
| OpenAI Codex CLI | `codex` | auto | `UserPromptSubmit`, `SubagentStart` | config and hooks read back by Codex 0.173.0; you approve the hooks in `/hooks`; no end-to-end turn run |
| Gemini CLI | `gemini` | auto (experimental) | `BeforeAgent` | from the documentation, **not tested** on a real install |
| Cursor | `cursor` | guided (MCP + rules file) | no per-message hook that can inject | user: `~/.cursor/mcp.json`; project: `.cursor/mcp.json` + `.cursor/rules/corthexis.mdc` (`alwaysApply`); no global rules file is verified, none written |
| VS Code Copilot | `vscode` | guided (MCP + rules file) | no per-message hook that can inject | user: `code --add-mcp` (nothing written if `code` is absent); project: `.vscode/mcp.json` + a block in `.github/copilot-instructions.md` |
| Cline | `cline` | guided (MCP + rules file) | no per-message hook that can inject | user: Cline CLI settings (the VS Code extension has its own file: paste `connect print`) + `~/Documents/Cline/Rules/corthexis.md`; project: `.clinerules/corthexis.md` only |
| Zed | `zed` | guided (print) | no hook | prints the `context_servers` block and the rules text; writes nothing (settings location and `.rules` not verified) |
| Codex, Copilot, Cline, Goose, Cursor (rules only) | `agents-md` | guided (rules) | no | a delimited block in `./AGENTS.md` (`--scope project`) |
| Continue, any other MCP client | `print` | guided (print) | no per-message hook that can inject | `connect print` gives the `mcpServers` block to paste |

The rules text tells the agent to call `memory_search` / `memory_get` before a task and
`memory_write` for durable facts. In a project it is a versioned file: no token, no absolute path
(the server entry is the bare `corthexis`, which must be on the PATH). A shared file
(`AGENTS.md`, `copilot-instructions.md`) only gets a `<!-- corthexis:begin -->…<!-- corthexis:end -->`
block; `disconnect` removes that block and nothing else.

`corthexis connect --list` shows the connectors and their level. Any other MCP client:
`corthexis connect print`. Search-only means the agent can call `memory_search` and
`memory_get` but nothing brings the notes to it unasked.

---

## Team / server mode

Shared memory for several people or agents: Docker, Postgres with pgvector, a token, the
dashboard and the hourly review.

Docker with Compose 2.20 or later, ~2 GB of RAM, 4 cores.

```bash
git clone https://github.com/ninabot-ch/corthexis && cd corthexis
./setup.sh                 # token, your notes folder, the model licence question
docker compose up -d       # → http://localhost:8420
```

`./setup.sh` writes `.env` (a random `CORTHEXIS_TOKEN`, the notes folder, your uid), builds
the image and asks which embedding model to use (see [Licences](#licences)). Without an
argument it points at `examples/agent-memory`; give it your folder:
`./setup.sh ~/.claude/projects/<project-slug>/memory` (where Claude Code keeps its memory)
or any folder of markdown notes. Unattended: `CORTHEXIS_ACCEPT_GEMMA_TERMS=1|0 ./setup.sh DIR`.

Open http://localhost:8420 and paste the token (`grep CORTHEXIS_TOKEN .env`). The first
indexing takes a few seconds per note on a CPU; the graph fills as it goes.

### Connect your agent (server mode)

**MCP** (any MCP client; Claude Code shown):

```bash
claude mcp add -s user --transport http corthexis http://localhost:8420/mcp \
  --header "Authorization: Bearer $(sed -n 's/^CORTHEXIS_TOKEN=//p' .env)"
```

`-s user` matters: a server declared in one project only is missing from every session
started elsewhere — the most common way a memory silently disappears.

**Recall at every message** (Claude Code hooks, standard library only, nothing to install):

```bash
python3 corthexis/hook.py install            # ~/.claude/settings.json — every session
python3 corthexis/hook.py install --scope local --project-dir ~/my-project   # one project
python3 corthexis/hook.py uninstall          # removes only its own entries
```

It installs a `UserPromptSubmit` hook and a `PreToolUse` hook on `Task|Agent`, reads the
token from `./.env` and keeps it in `~/.config/corthexis/` (mode 600). The block it adds is
framed as data, not instructions — notes are written by agents, and a note may carry an
order. Notes already given in a session are not given again.

**Without HTTP**: `pip install .` then `claude mcp add -s user corthexis -- corthexis mcp`
with `CORTHEXIS_DATABASE_URL` and `CORTHEXIS_EMBED_URLS` in its environment (stdio).

**Without Docker or Postgres**: `CORTHEXIS_DATABASE_URL=sqlite:////home/me/.local/share/corthexis/index.db`
keeps the index in one SQLite file (standard library + numpy). Same search, same recall,
same review; meant for one user and a few thousand notes — no HNSW (exact scan, ~1 ms at
800 notes), one writer at a time, and the recall bench and profile switches need Postgres.

## Projects and levels

A memory is one project and every note is at the default level until you say otherwise;
nothing above changes a standalone install. When several teams share one memory:

- **one notes folder = one project** (`CORTHEXIS_MEMORY_PROJECT=radio` on that folder's
  indexer); names, links and history are per project, and a project named `shared` is
  readable next to one's own;
- a note's frontmatter may carry `classification: confidential` — five levels, `public` <
  `team` < `project` (default) < `confidential` < `restricted`; an unknown value is
  `restricted`, an edit of the file never lowers a level;
- `CORTHEXIS_RECALL_PROJECTS=radio,shared@1` gives a process (the recall hook, the MCP
  server, the CLI) its scope: the notes of `radio` up to `project`, of `shared` up to
  `team`. The scope holds at every stage of the search and for a note quoted by name;
  every scoped read is in the access log (`note_access`).

[CHANGELOG 2.1.0](CHANGELOG.md) has the whole of it; [SCHEMA.md](SCHEMA.md) the field.

## The dashboard

| | |
|---|---|
| **Graph** | notes as neurons, `[[links]]` as synapses, broken links as red ghosts. Modes: *Synapses* (links), *Constellation* (position = meaning), *Age*, *Health* (only flagged notes lit). Live: a note written by an agent flashes. |
| **Recall** | the same search as the agents', with scores and excerpts. |
| **Health** | score 0-100 and its history, findings grouped by severity with the remedy and the notes concerned, open problems and mean time to fix. |
| **Repairs** | relink, merge, rename, close a dormant project: each is a proposal with the full diff; approve to write (a copy of what is overwritten is kept, and a note edited in between makes the repair refuse itself). |
| **Bench** | hit@1, hit@5, MRR on your own questions; add questions, run it, see regressions. |
| **Pulse** | freshness, types, families, the model and servers in use, the licence. |

English and French (`?lang=fr`, `CORTHEXIS_UI_LANG`). Reading needs the token unless
`CORTHEXIS_DASHBOARD_PUBLIC=1`; writing always does. The port is bound to loopback: to
share it, put your own access proxy in front.

## What the review checks

Each check is a failure that happened in production before it was written down:

| Theme | Checks |
|---|---|
| chain | the MCP server answers when started the way a session starts it; embedding and reranking servers up; the indexer keeps up; the index is in sync with the files |
| structure | unreadable header, no description, no type, file outside the naming convention, very long notes |
| graph | `[[links]]` to missing notes (a replacement is suggested from renames), isolated notes |
| dates | notes without a date, reconstructed dates, a whole folder rewritten at once |
| drift | dormant projects still open, a description corrected but not the body, near duplicates, **contradictions** between notes (heuristic candidates; an optional local LLM judge via `CORTHEXIS_CONTRADICT_LLM_URL` confirms them; `CORTHEXIS_REVIEW_CONTRADICTIONS=0` to disable; the fix is a proposed « Superseded by » line, never an automatic rewrite) |
| security | key-shaped strings (kind and line only, never the value), text giving orders to the agent |
| recall | regressions of the bench |

Notifications: `CORTHEXIS_NOTIFY_WEBHOOKS` (JSON, or `slack+`, `discord+`, `ntfy+`,
`mattermost+`, `teams+` prefixed URLs) and/or `CORTHEXIS_NOTIFY_CMD` (a command fed the
message). One digest a day when the findings changed (`CORTHEXIS_REVIEW_DIGEST_AT`), at once
on a new critical problem. Test: `docker compose exec corthexis corthexis notify-test`.

From the sessions' side (is the server declared in the agent's configuration, is the hook
installed?) run `corthexis review --chain` on the agent's machine — `systemd/` has a timer.

## Profiles

| Profile | Embedding | Reranker | For | Query p50 | MRR |
|---|---|---|---|---|---|
| `leger` (default) | EmbeddingGemma-300m Q8, CPU | — | 4 cores, 4 GB | 53 ms | 0.82 |
| `standard` | same, CPU | bge-reranker-v2-m3, background only | ≥ 8 cores, ≥ 16 GB | 35 ms | 0.82 (0.84 reranked) |
| `gpu` | same, GPU | Qwen3-Reranker-0.6B, every search | a GPU with ≥ 4 GB | 13 ms | 0.88 |

Figures: memory bench of 03.10.2026 (300 questions in French, English and German over a real
corpus, hybrid search; GPU pass on an Intel Arc Pro B60). On the same bench the 1.x model,
MiniLM, scored 0.55 and the MIT fallback, multilingual-e5-base, 0.74.
`docker compose exec corthexis corthexis profile` recommends one for the machine.

```bash
# GPU, Intel Arc (SYCL) or NVIDIA (CUDA, needs the NVIDIA Container Toolkit)
echo CORTHEXIS_MEMORY_PROFILE=gpu >> .env
docker compose -f docker-compose.yml -f docker/compose.gpu-intel.yml --profile rerank up -d
docker compose -f docker-compose.yml -f docker/compose.gpu-nvidia.yml --profile rerank up -d
```

Apple GPU: Docker has no Metal — run `docker/embed/run.sh` natively (`LLAMA_SERVER=llama-server`)
and set `CORTHEXIS_EMBED_URLS`. Several servers of the same model can be listed (GPU then CPU):
a server that fails is skipped for 30 s, and a server answering another dimension is refused
instead of polluting the index. Changing the embedding model builds a new index generation
next to the active one; searches use the old one (keywords only while the model differs) until
the new one is complete.

Docker hosts whose address pools are exhausted: add `-f docker/compose.bridge.yml`.

## Licences

**The code** is Apache-2.0 ([LICENSE](LICENSE)). The dashboard ships d3 (ISC) and marked
(MIT), see [NOTICE](NOTICE). **No model weights are shipped**: they are downloaded on first
run, pinned to a repository commit and checked against their SHA-256.

The default embedding model, **EmbeddingGemma-300m** (Google), is distributed under the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms), which are not an open-source licence
(use restrictions apply). `./setup.sh` shows their summary and asks; the decision is recorded
with the version of the terms, the date and who answered (`licence.json` in the models
volume). If you decline, or do not answer, CortHeXis runs **multilingual-e5-base** (MIT)
instead, with no loss of function — recall is a bit lower. Change your mind later:

```bash
docker compose run --rm corthexis-embed-fetch python /opt/corthexis/models.py setup --accept
docker compose restart corthexis-embed corthexis    # the index is rebuilt with the new model
```

A machine without internet access: copy the GGUF file into the models volume (`gguf/`); it
is used if its hash matches. Mirror: `CORTHEXIS_MODEL_BASE_URL`.

## Upgrading from CortHeXis 1.x

1.x kept a SQLite index next to the notes (MiniLM, `CORTHEXIS_NOTES_DIR`, `CORTHEXIS_DB`).
`corthexis migrate` carries it over without loss — archive first, every note and every date
checked before the switch, the old index left untouched for a rollback. See
[docs/MIGRATION.md](docs/MIGRATION.md).

## What is where

Everything shown on [corthexis.com](https://corthexis.com) and on the
[demo](https://demo.corthexis.com) runs from this repository.

| | This repository | SOKKAN 3.x |
|---|---|---|
| Engine: store, hybrid search, reranker, dates and provenance | ✓ | ✓ (same code) |
| Recall at every turn and in sub-agents (Claude Code hook) | ✓ `corthexis hook install` | ✓ in every session it starts |
| MCP `memory_search` / `memory_get` / `memory_write` (stdio, HTTP + Bearer) | ✓ | ✓ |
| Review: score, findings, history, digest, repairs with approval | ✓ | ✓ CortHeXis tab |
| Dashboard: graph, recall, health, bench | ✓ `corthexis serve` | ✓ CortHeXis tab |
| Recall bench, gated profile/model switch | ✓ `corthexis eval` | ✓ + Magnitude memory card |
| Migration from 1.x / SOKKAN 2.x | ✓ `corthexis migrate` | ✓ automatic on upgrade |
| Projects (one folder = one project, scoped recall) and five classification levels with audited recall | ✓ `CORTHEXIS_RECALL_PROJECTS`, `classification:` | ✓ projects, teams and clearances from SSO groups |
| Agent cockpit: parallel sessions, approvals, board, terminals | — | ✓ |

**CortHeXis alone** if you want a memory for the agents you already run (Claude Code or
anything that speaks MCP). **[SOKKAN](https://sokkan.ch)** if you also want the cockpit that
runs those agents: its memory tab *is* CortHeXis, installed and wired for you, and its
projects, teams and clearances drive the scope of every recall. The
`SOKKAN_*` variable names are read as a fallback of the `CORTHEXIS_*` ones.

What we run ourselves that is not in this repository: our notes (see
[About the examples](#about-the-examples)) and the 300 questions of the reference bench
written on them (see [bench/README.md](bench/README.md)).

## Configuration

Every setting is a `CORTHEXIS_*` variable; [.env.example](.env.example) lists the ones of the
Docker install, [docs/ENGINE.md](docs/ENGINE.md) all of them (store, search, recall, review
thresholds, profiles, models). The command line (`corthexis --help`) is in the image:

```bash
docker compose exec corthexis corthexis status
docker compose exec corthexis corthexis search "how do we deploy?"
docker compose exec corthexis corthexis get deploy-runbook
docker compose exec corthexis corthexis review | head
docker compose exec corthexis corthexis eval add "how do we deploy?" deploy-runbook
```

## About the examples

`examples/agent-memory/` holds eight engineering notes written for this repository — the
HTTP 202 trap, the browser profile lock, the YAML colon that silently kills recall — useful
to anyone and specific to no one. `examples/mirabeau-conseil/` is the corpus of the public
demo: 38 notes of a **fictional** consulting firm, in French, with one broken link left on
purpose so that the review has something real to find.

Neither is a sample of the corpus CortHeXis was built on. That one is private — months of
notes written while actually running a company, infrastructure and commercial detail in
nearly every file — and a redacted copy would leak by its shape alone. The engine is real
and it is all here; the proof that matters is what it does with your notes.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check corthexis tests && .venv/bin/pytest -q
# the store tests always run on SQLite; their Postgres runs (and the dashboard and bench
# tests) need a Postgres with pgvector:
docker run -d --name cx-test-pg -p 127.0.0.1:55432:5432 -e POSTGRES_USER=cx \
  -e POSTGRES_PASSWORD=test pgvector/pgvector:pg16
CORTHEXIS_TEST_PG_DSN=postgresql://cx:test@127.0.0.1:55432/postgres .venv/bin/pytest -q
```

[SCHEMA.md](SCHEMA.md) — the note format · [docs/ENGINE.md](docs/ENGINE.md) — the engine ·
[docs/DEMO.md](docs/DEMO.md) — a public read-only showcase · [bench/README.md](bench/README.md) —
the recall benches · [CHANGELOG.md](CHANGELOG.md)
