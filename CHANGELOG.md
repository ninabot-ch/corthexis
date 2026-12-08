# Changelog

## 2.2.0 — unreleased (local-first)

One user, one machine, no Docker: `corthexis init`, `corthexis index`, `corthexis connect
<tool>`. The server install (Docker + Postgres) is unchanged and stays the team mode.

Measured on a real agent memory (867 notes, 9 313 passages, multilingual-e5-small, no
server): 33/35 real questions find the expected note in the top 5 (29/35 first), 87 ms per
search; full index 10 min on 16 cores, peak 1.5 GB, a 56 MB SQLite file.

- **Cosine thresholds per embedding model (`corthexis/calib.py`).** The e5 models pack all
  their cosines between ~0.75 and ~0.99: with the defaults, the review counted 361 902
  "near-duplicate" pairs on that memory and `memory_write` would have refused nearly every
  new note. e5: review duplicate 0.985 (13 pairs, EmbeddingGemma finds 7 at 0.86 on the same
  notes), contradiction candidates from 0.88 within each note's 8 nearest neighbours,
  `memory_write` refusal at 0.955 (a re-submitted
  note scores 0.956-0.995, the best other note 0.894-0.96). Server models keep 0.86 / 0.72.
- **Contradictions need a judge to be reported.** Without `CORTHEXIS_CONTRADICT_LLM_URL` the
  candidates are only counted (`skipped`): on the real memory the strongest heuristic pairs
  were look-alikes. Notes of one series (`…-journal-04-…` / `…-journal-05-…`, a hub and its
  sub-notes) are never compared: successive states, not two claims. With a judge,
  `CORTHEXIS_REVIEW_CONTRADICT_MAX` (20) bounds the NEW judge calls per review and verdicts
  are cached by note content: successive reviews walk down every candidate (the heuristic
  order is weak: a planted contradiction ranked ~1 800th of 3 640 on the real memory).
  Judge answers up to `CORTHEXIS_CONTRADICT_LLM_MAX_TOKENS` (8000: a reasoning model spent
  all of 500 thinking); an empty answer is a reported failure, never "unsure". Checked with
  a local 27B reasoning model: the planted contradiction (« runs on host A again since
  01.12 » vs « runs on host B since 16.11 ») judged `contradiction` with both facts, two
  look-alike pairs `compatible`, 13-19 s per pair. With a judge, the candidates are ordered
  by the cosine of their two disputed sentences (`CORTHEXIS_REVIEW_CONTRADICT_RERANK`, on):
  the planted pair moved from rank 1 818 to 137 of 3 549; costs one encoding of the
  candidate sentences per review (~2 min on CPU for that memory). First judged pass on that
  memory (25 pairs, 12 min): one real stale contradiction confirmed (a deploy timer
  « disabled, deploy by script » in one note, « deploys every push within 10 min » in
  another); 9 answers were cut at 4000 tokens, hence 8000 by default.

- **Warm local recall: `corthexis recall-daemon`.** In the single-user install the recall hook
  reloaded Python and the ONNX model at every message (about 2.3 s on 16 cores with e5-small).
  The hook now falls back to the in-process recall once, starts the daemon detached, and the
  next messages are answered over a user-only Unix socket (about 0.08 s). One daemon at a
  time (pidfile lock), idle exit after `CORTHEXIS_DAEMON_IDLE` seconds (default 1800), sees
  notes indexed meanwhile, same output as `POST /api/recall/hook`; Codex / Gemini format
  adaptation stays in the hook. `CORTHEXIS_DAEMON=0` disables it; a configured service still
  wins. `recall.respond()` factors the hook's gates out of `recall.main`.
- **Guided connectors: `corthexis connect cursor | vscode | cline | zed | agents-md`** (MCP server
  plus a short rules file telling the agent to `memory_search` / `memory_get` before a task and to
  `memory_write` durable facts). Only documented paths are written: Cursor `mcp.json` and
  `.cursor/rules/corthexis.mdc`; VS Code `code --add-mcp` (user) or `.vscode/mcp.json` and
  `.github/copilot-instructions.md` (project); Cline CLI settings and `.clinerules/`; a
  delimited block in `AGENTS.md`. Zed prints (its settings location is not verified). A project
  file holds no token and no absolute path; a shared file only gets a
  `<!-- corthexis:begin/end -->` block, which `disconnect` removes.
- `server.json` (official MCP registry format, PyPI package, stdio) and a manual-only
  `mcp-registry.yml` workflow. Nothing is published: the package is not on PyPI yet.
- **Review: `contradiction` finding.** Two notes of the same project that state incompatible
  facts (« deploys go through X » vs « we no longer deploy through X since… »). Stage a, free:
  close pairs (cosine from `CORTHEXIS_REVIEW_CONTRADICT_LOW`=0.72 up to the duplicate
  threshold) sharing rare tokens, with a divergence signal (different numbers / ports /
  versions, or a « no longer / replaced / désormais / n'est plus » marker on one side only),
  ranked and capped (`CORTHEXIS_REVIEW_CONTRADICT_MAX`=20). Without a model only strong
  candidates come out, severity *info* ("possible contradiction": a guess must not sink the
  score). Stage b, optional: `CORTHEXIS_CONTRADICT_LLM_URL` (+ `_MODEL`, `_KEY`, `_TIMEOUT`),
  any OpenAI-compatible endpoint, judges each pair with the notes passed as data; only
  `contradiction` verdicts come out (severity *warn*, with both facts, the newer note and a
  suggestion). Verdicts are cached by (hash A, hash B, model) in the review history. Off with
  `CORTHEXIS_REVIEW_CONTRADICTIONS=0`. New repair `supersede` (proposal + approval, dashboard
  button): « ⚠️ Superseded by [[newer]] on <date> : <fact> » at the top of the older note.
  Nothing is ever rewritten automatically; no existing threshold or weight changed.
- **`corthexis init [NOTES_DIR]`**: single-user setup with no Docker. Writes
  `~/.config/corthexis/config.env` (mode 600, never replaced without `--force`): notes folder,
  SQLite index URL, and the new `local` embedding profile (fastembed in process;
  multilingual-e5-small, MIT, by default — registered in fastembed on first use; `--model
  e5-large` (MIT) or `minilm` (Apache-2.0); e5 gets its query/passage prefixes). Recall
  thresholds for the three local models measured with `bench_recall` (see recall.py). No licence question. The configuration reads that file when the
  variables are not set in the environment (the environment wins).
- **`corthexis connect <tool> [--scope user|project] [--dry-run]`**, `disconnect`,
  `connect --list`: connectors for Claude Code (auto), OpenAI Codex CLI (auto; MCP in
  `config.toml`, hooks `UserPromptSubmit` and `SubagentStart`) and Gemini CLI (auto,
  experimental, untested on a real install), plus `print` for any MCP client. Idempotent, only
  removes its own entries, `.bak` before rewriting, no token in any file.
- The recall hook (`corthexis/hook.py run --client codex|gemini`) speaks the Codex and Gemini
  CLI events and, with no service configured, recalls in process from `config.env`.
- README: "Quick start (local, no Docker)" first; the Docker/Postgres install is "Team /
  server mode".
- **`memory_write` (MCP) and `corthexis write`: a write path that prevents what the review
  finds afterwards.** Create / update / append a note file (frontmatter with a `>-`
  description, kebab-case name, atomic write, path kept inside the notes folder). A `create`
  very close to an existing note (the review's duplicate threshold) is refused with the
  candidates; a body above the review's giant-note size warns, above 2x is refused; an obvious
  secret is refused; a write outside the caller's project scope is refused. The tool is
  offered by default only for a local single-user memory (SQLite index, no scope or one
  project); a server (Postgres) install stays read-only over MCP unless
  `CORTHEXIS_MCP_WRITE=1`. `CORTHEXIS_MCP_WRITE=1|0` always decides.
- **A SQLite store: CortHeXis without Docker or Postgres.**
  `CORTHEXIS_DATABASE_URL=sqlite:////abs/path/index.db` (or `sqlite:///relative.db`) keeps
  the whole index in one SQLite file (WAL), with the standard library's `sqlite3` and numpy
  only — no new dependency. Same surface and semantics as the Postgres store for everything
  the indexer, the recall hook (including its in-process fallback), the MCP server and the
  dashboard read: versions and dates, generations, projects and levels, links, recall and
  access logs, the review (its history lives in the same file). The search is the same
  hybrid ranking: embeddings are kept as float16 like pgvector's `halfvec`, the dense side
  is an exact numpy scan of the generation's chunks (cached in memory, reloaded when the
  file changes), the lexical side the same IDF head/body score. On a corpus below
  20 000 chunks, where Postgres also scans exactly, both stores return the same top k
  (parity test on the bench corpus + `examples/agent-memory`).
  Limits: one user (one writer at a time), no HNSW (brute force: ~1 ms per search at
  800 notes / 2 900 chunks of 768 dims, ~17 ms at 12 000 notes / 42 000 chunks, plus a
  one-off load of the cache), the recall bench and the profile switches stay Postgres-only.
  A Postgres URL behaves exactly as before.
- `corthexis.storebase.open_store()` picks the backend from the URL; every caller opens its
  store through it. `Generation`, `SearchConfig`, `StoreError`, `ProjectView` moved to
  `corthexis.storebase` (still importable from `corthexis.store`).
- The store, truth-suite, recall, scope, levels and review tests run on both backends: the
  SQLite runs need no Postgres, so they always run.

## 2.1.3 — 2026-11-18

- **A note written after indexing began is dated, even while the history is still empty.**
  On a new host with an empty memory, every pass before the first note counted as the
  bootstrap of an existing corpus, so the first notes ever written were dated « unknown »
  (no date, no sort, no « Updated … »). The indexer now knows since when its store has been
  indexing (its oldest generation); a note whose file is newer than that is born now. Same
  fix as SOKKAN 3.6.7.

## 2.1.2 — 2026-10-10

- **The local fastembed model is loaded once per process.** A `LegacyEmbedder` built anew at
  every store re-check reloaded the model (4-13 s on a small host); a recall hook with a 5 s
  budget then timed out and the prompt waited. The model is now cached per (model, cache
  directory), shared by every embedder of the process. Same fix as SOKKAN 3.4.4.

## 2.1.1 — 2026-10-09

- `/api/search` takes `projects=a,b`: one instance can serve several corpora (one per
  character of a game, one per product…) and the caller asks for the ones it needs. The
  scope is narrowed by the service's own (`CORTHEXIS_RECALL_PROJECTS`), never widened; an
  empty or unknown list finds nothing. Each result now carries its `project`.

## 2.1.0 — 2026-10-08 — « Projects and levels »

The engine of SOKKAN 3.2–3.4 (multi-project, classification), usable alone. A standalone
memory does not have to know about any of it: one project, every note at the default level,
every call as in 2.0.

### Projects
- Every note belongs to **one project** (`notes.project`, default `default`); names are
  unique **per project**, so are links and the version history. One notes folder = one
  project (`CORTHEXIS_MEMORY_PROJECT` for the indexer of that folder).
- A **scope** is the set of projects a caller may read (`corthexis.scope`): `None` = no
  scope (everything, as before); a tuple of projects = only their notes; an empty scope =
  nothing. Fail-closed: a note without a project counts as `default`, an invalid project
  name is dropped and never widens the scope.
- The scope is applied **at every stage** of a search (dense, lexical, final guard) and by
  the recall (ranking and quoted names alike: a note of another project "does not exist",
  even quoted by its full name). A shared project `shared` resolves after the caller's own.
- Review: `PgSource(store, project=…)` reads one project — near duplicates and renames
  never pair notes of two projects.

### Levels
- Five levels on a note, stored as a rank: `public` (0) < `team` (1) < `project` (2,
  the default) < `confidential` (3) < `restricted` (4). Frontmatter `classification:`
  takes the id, the rank or your own label (`CORTHEXIS_CLASSIFICATION_LABELS`, five
  labels); a value that is set but not understood is `restricted`, never `public`.
- A scope entry may carry a **clearance**: `radio@3` = the notes of `radio` up to
  `confidential`; a bare `radio` reads up to the default level, so an entry that lost
  its clearance on the way can only see less. Two entries for one project keep the lower.
- An index upsert **never lowers** a level (an edit of the file cannot declassify a
  note); `Store.set_level` does, with a floor per note (`note_level_floor`) that a later
  write cannot go under. `Store.session_level` = the highest level a session obtained.
- **Audited recall**: every injection and every scoped read lands in `note_access` (who,
  via which path, which note, at which level, for which query); `Store.access_log` reads
  it. The MCP `memory_get` logs its reads when the server runs with a scope.

### Service, MCP, hook
- `CORTHEXIS_RECALL_PROJECTS=radio,shared@1` scopes the recall hook, the MCP tools and the
  CLI of that process; `CORTHEXIS_RECALL_REQUIRE_SCOPE=1` makes the hook recall nothing
  without one (what SOKKAN sets). Results carry `project` and `level`.
- `corthexis.service.search / get / links` take `projects=`; `service.get_record` gives the
  record a caller may read.

### Migrations
- `0011_note_project` (project column, existing notes → `default`), `0012_project_names`
  (unique per project; links, history and recall log carry the project), `0013_classification`
  (level, floor, `recall_log.level`, `note_access`). Applied by `Store.migrate()` on first
  open, in place, nothing moved — tested on a frozen 2.0.0 database
  (`tests/fixtures/schema_2_0_0.sql`).
- Compatibility: `Store.get_note(name)` reads the default project; `resolve_note(name,
  scope)` is the scoped lookup. `IndexStore.note_names(generation, project=…)`.

## 2.0.0 — 2026-10-05

CortHeXis becomes a product of its own: the memory engine of SOKKAN 3.0, usable alone.

### Engine
- **Postgres + pgvector** store instead of SQLite: notes, version history, passages in
  index **generations** (a model change builds a new generation next to the active one),
  links, recall log, review history, bench.
- **Hybrid search**: dense (HNSW, exact scan on small corpora) + IDF-weighted keywords on
  the head and the body, linear blend tuned per model (RRF optional), optional reranker.
  Results carry their age and the provenance of the date.
- **Embeddings by llama.cpp**: EmbeddingGemma-300m (Q8) by default, downloaded at first run
  after the Gemma Terms of Use are accepted, with **multilingual-e5-base (MIT)** as the
  fallback; pinned files checked against their SHA-256; chain of servers (GPU then CPU)
  with dimension checks. Profiles `leger`, `standard`, `gpu`. Bench: MRR 0.82 (Gemma, CPU),
  0.88 (GPU with reranker), against 0.55 for the 1.x MiniLM.
- **Indexer**: incremental, watch + periodic, naming convention kept by lossless repairs,
  link-insensitive dates with provenance, `MEMORY.md` within the session's budget.
- **Recall at every turn** (`UserPromptSubmit`) and for sub-agents (`PreToolUse` on
  `Task|Agent`), threshold per model, deduplicated per session, logged.
- **Review**: chain checks (MCP handshake, model servers, indexer), structure, graph,
  dates, drift (dormant projects, description ≠ body, near duplicates), security
  (secrets, injected orders), bench regressions; score, history, time to fix, alert policy.
- **Repairs** as proposals with a diff (relink, merge, rename, close), applied
  all-or-nothing after approval, with a backup.
- **Recall bench** on your own notes (harvested from transcripts, written, generated),
  with regressions as review findings; gated profile/model **switch** with rollback.

### Service
- `corthexis serve`: indexer + reviewer + dashboard + **MCP over HTTP** (`/mcp`, Bearer)
  in one process; `corthexis mcp` for stdio.
- **Dashboard** open-sourced (was private): graph, recall, health, repairs with approval,
  bench, pulse; English and French; demo mode.
- **Recall hook** for Claude Code with `install` / `uninstall` (standard library only).
- **Notifications** by webhooks (JSON, Slack, Discord, ntfy, Mattermost, Teams) or a command.
- `docker compose`: `db`, `corthexis-embed-fetch` (licence + download), `corthexis-embed`,
  `corthexis-rerank`, `corthexis`; GPU overrides (Intel SYCL, NVIDIA CUDA); `setup.sh`.
- CLI: `index`, `search`, `get`, `status`, `review`, `eval`, `normalize`, `migrate`,
  `models`, `profile`, `hook`, `notify-test`.

### Migration
- `corthexis migrate` from a 1.x (or SOKKAN 2.x) SQLite index — archive, plan, normalize,
  dates, index, verify, switch; resumable; see docs/MIGRATION.md.
- `CORTHEXIS_NOTES_DIR` is still read; `CORTHEXIS_DB`, `CORTHEXIS_EMBED_BACKEND`,
  `CORTHEXIS_EMBED_URL`, `CORTHEXIS_ALERT_CMD` are gone. `selfcheck` became `review --chain`.
- Examples moved to `examples/agent-memory/` (file names in the convention) and the
  fictional demo corpus `examples/mirabeau-conseil/` added.

### Bench
- **Public recall bench** (`bench/`): 60 questions in French, English and German over the
  demo corpus, `bench/demo/bench.py` to rerun it, results for four model setups, and the
  method of the private 300-question reference bench. `corthexis eval import FILE.jsonl`
  loads a written bank.

### Fixed
- The "whole memory rewritten at once" warning fired on any fresh clone or backup restore:
  it now looks only at notes whose age comes from the file.
- Recall: one word of a note's name in the message ("deploy", "mission") forced that note
  into the context; it now takes the full name, or two segments of it as whole words.
- Review: an Exoscale key identifier alone (the public half of the key) is no longer reported
  as a secret; it is when its secret sits in the same note.
- Normalize: renaming a note to the convention re-attaches the links written with its old
  name or a slug variant of it (`[[Team Calendar]]`, `[[team_calendar]]`).
- Migration: a note owned by another user keeps its date instead of failing the step.

## 1.x — 2026-09-16

First public version (unversioned): SQLite index, MiniLM embeddings (local, HTTP or OpenAI-compatible),
MCP stdio server, filesystem-watch reindexing, `selfcheck`.
