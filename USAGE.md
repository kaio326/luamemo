# Using luamemo

The day-to-day reference: where the data is, how memory keeps itself tidy, the `memo`
commands, settings and the codebase map. The MCP tools an agent calls are in
[mcp/README.md](mcp/README.md).

## Where your data lives

| Path | What |
|---|---|
| `~/.local/share/luamemo/<name>.db` | one database per project (`$XDG_DATA_HOME/luamemo`; the directory is 0700, the files 0600). An org's projects on one machine share one. |
| `~/.local/share/luamemo/models/` | the models `memo model install` put there, one folder each (`<name>-<the revision's first 7 hex digits>/`, e.g. `potion-base-8M-f16-bf8b056/`, with its licence `NOTICE`); an unfinished install's files are in `.<name>-<revision>.part/`, which the same install goes on with, and which you can delete |
| `~/.local/share/luamemo/backups/` | `memo backup`'s copies, and the daily automatic ones (`<name>-auto-<id>-<date-time>.db`, the newest 7 kept) |
| `~/.config/luamemo/` | `vault.key` (the vault's key), `keyring.db` / `keyring.key` (this device's identity), `orgs.json` (which database each org uses), `trusted_rc` (settings files you trusted), `clients.json` (the MCP clients that started luamemo: names and versions) — `MEMO_FEDERATION_DIR` moves it |
| `<project>/.luamemorc` | the project's settings: which database, which embedder (kept out of git) |
| `~/.luamemorc` | settings for every project |

A database holds the project's memories and their vectors, knowledge-graph facts,
observations, feedback, learned weights and the vault's encrypted secrets. SQLite's
write-ahead log lets the MCP server, `memo` and the hooks use it at the same time.

```bash
memo backup                           # a consistent copy, safe while agents use the database
memo backup ~/safe/my-app.db
memo export > my-app.jsonl            # memories + facts as JSON Lines (vectors too, unless --no-vectors)
memo import my-app.jsonl --db other   # into another database — re-embedded if its embedder differs
```

Background maintenance also backs each database up on its own, at most once a day
(`MEMO_BACKUP_INTERVAL_HOURS`, 24; 0 turns it off) and before it changes anything: the
same copy as `memo backup`, opened again and checked (`PRAGMA integrity_check`) — a copy
that fails is removed and the run reports it — keeping the newest `MEMO_BACKUP_KEEP` (7)
of that database (`<name>-auto-<id>-<date-time>.db`; `<id>` tells two databases with one
file name apart). When a backup holds less than half the memories an earlier one (taken
since the last kept one) holds, the newest of those that still holds at least half is kept
besides — whatever the rotation, or a count that grows back, says — until you delete it: a
database emptied by mistake and noticed a week later still has its last good backup. Once
a backup is kept, only backups taken after it are measured: emptied again after it grew
back, the regrown database's newest backup is kept too, and deleting a kept one never makes
an older, fuller one kept in its place. The session brief, `memo doctor` and `memo
maintain` run by hand name each one until then (a background run's log line names them
when it takes a backup); delete it once the smaller database is what you want.
Maintenance never removes a backup you made with `memo backup`. With
`MEMO_MAINTENANCE_BACKGROUND=false` no automatic backup is taken (there is no background
run): run `memo maintain` or `memo backup` yourself. A copy whose process died is left
under the backup's name plus `.partial-<random>`, never under a backup's name; the next
automatic backup removes its own, and one of `memo backup`'s can simply be deleted. A backup keeps what the database held
then — memories deleted since, and the vault's secrets (encrypted), stay in the automatic
ones until they rotate out, about a week (a kept one: until you delete it).

### Restore a backup

1. If the database looks damaged, copy it first — the file and its `-wal` and `-shm`
   beside it — while they are there: when the last program using a database closes it,
   SQLite folds the `-wal` into the file and deletes it.
2. Stop what uses the database: the agents' sessions (their MCP servers) and any
   `memo maintain`.
3. Move the database file and its `-wal` and `-shm` aside (keep them), and copy the
   backup in under the database's name. All three go: an old `-wal` next to a restored
   file would be replayed over it.
4. Start a session (or `memo doctor`) and check it.

To look into a backup without restoring it, copy it first and point `MEMO_DB` at the
copy: an open database can change (maintenance runs on it), and the backup must not.

A backup is the database alone: keep `~/.config/luamemo/vault.key` too, or the secrets
in it can't be read. Importing the same export twice adds nothing. Moving to another
embedder: `memo config set …` then `memo reembed --all` ([EMBEDDERS.md](EMBEDDERS.md)).

## How memory stays tidy

Every memory has an `importance` (0–10, default 1) and an optional daily `decay_rate`,
and sits in a **tier**: 0 ephemeral, 1 working, 2 consolidated, 3 core. The tier follows
the importance unless it is set (`< 0.3` → 0 · `< 5` → 1 · `< 9` → 2 · `≥ 9` → 3), and
search hides tier 0 unless asked (`tier_min: 0`).

Self-maintenance is on by default and runs beside the agent, never inside its calls: a
write that makes it due starts `memo maintain` as a silent background process (so does
the session brief, once a day, when a review is due or the usage log is to be pruned),
and a search never waits on a language model. Each run first takes the daily checked
backup when one is due (above, "Where your data lives"; not when maintenance runs inside
the write, `MEMO_MAINTENANCE_BACKGROUND=false`), and then does three things:

- **The digest** promotes memories proven useful, folds related ones into observations
  and lets stale scratch notes fade.
- **Summarizing:** old, low-weight memories are summarized once a day by the language
  model you configured (`MEMO_GEN_MODEL`; without one they are joined as they were). It is
  one of two kinds, both run inside luamemo's own process, on this machine:
  - **`gemma-4-E2B`**, on luamemo's own engine: nothing else to install but the model
    (`memo model install gemma-4-E2B`, 1.9 GB) and the engine's C kernels (`memo nn
    install`, under 1 MB). Each release has the kernels ready-built for Linux (x86-64 and
    arm64, with glibc 2.34 or newer: Ubuntu 22.04, Debian 12, RHEL 9) and for Macs with
    Apple silicon; elsewhere the same command builds them from the package, in about half
    a minute, with gcc or clang. A batch of 20 memories takes
    about half a minute on two threads of a desktop CPU and about 1 GB of memory, most of
    it pages of the model's file that the system can take back. An answer that is not a
    finished title and body is never stored: its memories stay as they were.
  - **An instruct `.gguf`** of your own (its path), on the GGUF runtime (`memo gguf
    install`). Its prompts are written in the chat format its template names (Gemma 4,
    Gemma 1–3, ChatML or Granite), with what the template adds unasked: its default
    system turn, and the empty thinking block a thinking model's template opens a plain
    answer with (Qwen3.5); for a model whose template names another format, set
    `MEMO_GEN_MARKUP`. With `MEMO_GEN_BACKEND=nn` the file runs on luamemo's own engine
    instead, which needs only the C kernels (`memo nn install`) and for now can run two
    families, SmolLM2 and Qwen3.5; any other file is refused with the reason. Of Qwen3.5
    it runs the models that are no mixture of experts, in a file without the layers that
    predict further tokens: llama.cpp's converter leaves them out with
    `convert_hf_to_gguf.py --no-mtp`.

  `memo doctor` shows the model, the engine that runs it, its format, and what is missing
  when it can't run.
- **Folding never deletes at once.** A memory folded into a summary or an observation is
  archived — hidden, kept for 30 days — and then reviewed against what replaced it. It is
  deleted only if it was never shown useful or the summary holds its facts; otherwise the
  missing facts are added to the summary and it waits again (restored, never deleted,
  after two such corrections). A summary that drops a negation the original holds ("never
  hits 1.0" became "caps at 1.0") is corrected the same way, useful or not; and a
  decision, or a memory of importance 3 or more, is never deleted on a language model's
  summary alone — it stays archived (hidden from search) and is held again at each
  review, until its summary is marked wrong or is gone; no command releases a hold yet. If what it was folded into has since disappeared it is
  given back too — restored to its tier, or, for a tier-0 memory, kept (back as it was,
  hidden like any tier-0 memory); raw conversation the digest folded into an observation
  is the one exception: deleted unless it was ever useful. Every deletion is recorded in
  the database's `.maintenance.log` (next to the file) first, and is not made if the
  record cannot be written.

`memo maintain` runs it by hand (below); learning from use adds to it
([LEARNING.md](LEARNING.md)).

## The memo CLI

`memo help` lists every flag, `memo COMMAND --help` those of one command. The commands:

| Command | What it does |
|---|---|
| `memo calibrate` | Set up a project: embedder, database, existing knowledge, [the repository's rules](#the-repositorys-rules), MCP clients (`--help`) |
| `memo mcp [--project P]` · `--print-config` | The MCP server, as clients start it / the entry that starts it ([mcp/README.md](mcp/README.md)) |
| `memo gguf [status / install]` | The in-process GGUF embedder's runtime: what is in use; install the release's prebuilt one |
| `memo nn [status / install [--build]]` | The C kernels of luamemo's own engine, which `gemma-4-E2B` needs, and a `.gguf` with `MEMO_GEN_BACKEND=nn`: whether this machine can use them; install the release's prebuilt ones, or build them where there are none (`--build`: always) |
| `memo model [status / install [NAME] [--quiet]]` | The models luamemo lists (potion-base-8M-f16 and potion-base-8M-q8, the static embedder's models in half precision and in 8 bits, and potion-base-8M, the same model in full precision; and gemma-4-E2B, the language model luamemo's own engine runs, a 1.9 GB download: see "Summarizing" above): size, licence, source, installed or not, or how much of an unfinished install has arrived; install downloads one — interrupted, the same command goes on where it stopped — (no NAME: the static model for this machine's free memory — q8 with less than 1 GiB available, f16 otherwise; unlike `memo calibrate`, it does not look at what is installed or set), checked against the SHA-256 this install ships, and prints the settings that switch a project to it and what a language model still needs to run here (`--quiet`: only the download and its result, as `memo calibrate`'s offer shows it) |
| `memo maintain [--scope S] [--all] [--digest] [--summarize] [--review] [--learn] [--quiet] [--max-seconds N]` | The maintenance that runs beside the agent — the digest, one batch of summarizing, the review of folded memories whose grace period is over, the learned reranker's training, the usage log's retention. A write that makes it due starts it in the background, silent (`<database>.maintenance.log` has the result); run by hand it prints a line per scope, and what went wrong. `--max-seconds N` (default 900): no part is started after N seconds, for the whole run however many scopes `--all` takes, and the review stops there, and so does an in-process language model's answer in progress (a summary cut short is never stored: its memories stay as they were; an observation whose wording is cut short is made from its best member's text instead); N must be a positive number or it is a usage error. The in-process models compute with `MEMO_MAINTAIN_THREADS` threads (2) here, and a run a write starts has a lower priority (`nice -n 10`) |
| `memo usage [--scope S] [--days N] [--gap SECONDS] [--json]` | What the usage log says about how your agent really uses memory — searches, follow-ups within `--gap` seconds (default 120: asked again / in other words), what was said afterwards, where a memory confirmed useful stood in the results. The search lines need `MEMO_FEEDBACK_ENABLED=true`; reads only. With `MEMO_SENSE_NUDGE` on (no usage log needed) it also says how often the prompt hook's nudge fired, why, at what cost in tokens, and what the agent wrote after a nudge and after a prompt without one (`--json` lists those memories) |
| `memo eval status / install / fetch / run / history / build-corpus` | The retrieval benchmarks on your machine — R@k, miss rate, bytes to the right memory — from an optional, checksum-checked kit ([eval/README.md](eval/README.md)) |
| `memo ping` / `memo doctor` | Health check (libraries, database, embedder) / corpus health (truncation, row sizes), whether the embedder answers one embedding of `MEMO_EMBED_DIM`'s size (exit 1 when not, with the fix: a model to install, the value to set), the static embedder's model folder, the GGUF runtime when the embedder or the language model runs on it (exit 1 when it doesn't load, or is missing with the embedder `gguf_ffi`; a warning when it is an older one that can't do everything), the language model's chat format (read from its file without loading it; exit 1 when it is one luamemo can't write), where the same-memory threshold comes from (a warning when the embedder was never measured), a backup kept because the database lost more than half its memories (a warning), how many of the repository's rules are kept and which of their files can't be used (a warning), and MCP clients too old for something luamemo needs |
| `memo write` / `search` / `recent` / `get` / `update` | The memories, as the MCP tools do |
| `memo delete ID` · `memo delete --scope S [--kind K] [--meta JSON] [--yes]` | Delete one (a `warning` in the answer when the observations made from it could not be removed), or preview a filter and delete it with `--yes` |
| `memo context QUERY` | Search, current facts and the repository's rules that fit, in one block formatted for an agent |
| `memo brief` | The session-start digest a hook injects (memories, code map, what waits for you: pending org decisions, a kept backup, hooks an upgrade left behind) |
| `memo kg assert / query / invalidate / timeline` | The knowledge graph — recording facts is for people and their scripts; `memo search` and `memory_search` return the current ones ([KG.md](KG.md)) |
| `memo promote` / `summarize` / `digest` / `consolidate` | Session promotion and maintenance |
| `memo sense` / `memo learn SCOPE [--status / --rollback]` | Feedback signals; the learned reranker ([LEARNING.md](LEARNING.md)) |
| `memo nudge [--why] [--session ID]` | The prompt hook's check (`MEMO_SENSE_NUDGE`): reads JSON turns on stdin; with the setting on, when the last prompt may settle something, prints the Claude Code hook answer (JSON: `hookSpecificOutput.additionalContext` holds the one-line reminder to save), and starts a detached memo that records the check for `memo usage` (never the text). `--why`: what the check found, on stderr — `off`, `not checked` (nothing a person typed), `none`, or the reasons. Always exits 0 ([HOOKS.md](HOOKS.md)) |
| `memo agent install \| uninstall \| status \| import-notes` | Claude Code: hooks in `~/.claude/settings.json`, a block in `CLAUDE.md`, the project's Claude memory notes moved into luamemo (`memo calibrate` does it; [HOOKS.md](HOOKS.md)) |
| `memo embed TEXT [--compare-to TEXT]` | The embedder's view of a text |
| `memo tune-weights --scope S` | Measure the best search blend; prints the `memo config set` that applies it |
| `memo reembed --scope S / --all` | Re-embed after switching embedders |
| `memo index ingest / update / refresh / search / outline / explore / status / invalidate / diff` | The codebase map (below) |
| `memo index rules [PATH] [--dry-run]` | The rules this repository keeps for coding agents: load them, and list which files each is about; with a `PATH`, only the ones about that file ([below](#the-repositorys-rules)) |
| `memo backup` / `export` / `import` | Copies and transfers (above) |
| `memo config list / get / set / unset / check / trust` | Settings ([SETTINGS.md](SETTINGS.md)) |
| `memo secret-store / secret-list / secret-delete / secret-execute` | The vault ([SECRETS.md](SECRETS.md)) |
| `memo org …` / `memo serve` | Team memory: a dev's replica and proposals; the central's pairing, review, directives ([FEDERATION.md](FEDERATION.md)) |
| `memo setup` | Write first-run instructions for an agent (`SETUP_CHECK`) |

`memo` works on the database the project's `.luamemorc` names (the project is
`calibrate --root` / `mcp --project` when given, else `MEMO_PROJECT`, else the nearest
directory from here upward with a `.luamemorc`, so any subfolder works). Output is JSON
unless a command says otherwise; exit status 0 is success, 1 means the command failed, 2
a usage error (a bad option or a missing argument).

## Settings

Every setting is a `MEMO_<NAME>` line in the project's `.luamemorc`, in `~/.luamemorc`
(every project), or an environment variable — the project's file wins. `memo config`
reads and changes them:

```bash
memo config list                          # every setting, its value and where it comes from
memo config set MEMO_DEDUP_THRESHOLD 0.9  # checked (type, range), then written
memo config set MEMO_RERANK_TOP_N 10 --user
memo config check                         # values that don't parse, names luamemo doesn't read
```

- Settings files are **data**: nothing in them runs.
- A project's `.luamemorc` is used only when **memo wrote it** (`memo calibrate`, `memo
  config set`) **or you trusted it**: one committed to git, downloaded with the project
  or edited by hand is ignored until you review it and run `memo config trust` (again
  whenever it changes).
- A project's file never names code to run: `MEMO_LUA`, `MEMO_LIB_SQLITE3`,
  `MEMO_LIB_SODIUM` and `MEMO_GGUF_SHIM` (and its older name `MEMO_GEMMA_SHIM`) are read
  only from the environment and `~/.luamemorc`.
- Names that begin with `MEMO__` are memo's own (the program it starts for background
  work, the environment it was started with): no settings file sets them, not even
  `~/.luamemorc` — memo ignores such a line and says so.
- A credential never goes into a setting: store it with `memo secret-store NAME` and
  refer to it — `MEMO_EMBEDDER_HEADERS='{"Authorization": "Bearer {secret:NAME}"}'`.
- Over MCP, settings are read-only (`memory_status` with `details`) — people change them
  with `memo config`.

[SETTINGS.md](SETTINGS.md) lists every setting with its default and meaning — generated
from the code (`memo config list --markdown`), so it can't fall behind.

## Codebase index

`memo index` maps a whole repository into searchable rows so an agent can find **where**
code lives and **what** a file defines without grepping or reading files. The map lives
in its own `codeindex:<project>` scope, apart from your memories, and costs nothing until
queried.

```bash
memo index ingest                         # the whole repository (scope codeindex:<project>: MEMO_SCOPE without its repo:)
memo index ingest --extensions lua,py     # instead: only these files
memo index ingest --exclude dist/,fixtures/   # instead: skip more (added to .git/, vendor/, node_modules/)
memo index search "where is dedup handled"
memo index outline lib/store.lua          # everything one file defines
memo index explore "store.write"          # callers and callees
memo index status                         # its size, and whether it is up to date
memo index diff --commit HEAD             # a commit's hunks, attributed to symbols
```

**The map keeps itself current.** Before every search, outline, explore and status, from
`memo` or an agent, luamemo compares the files with the map and indexes what changed: your
edits, the agent's, a `git checkout`. Files that did not change are not opened (about 15 ms
for a repository of 440 files), and only code whose text changed is embedded again.

- **A big change** (a branch switch, a rename across the project) is indexed for about 2
  seconds (`MEMO_INDEX_REFRESH_BUDGET_MS`); the rest goes on in the background, and the
  answer says how many files may still be out of date.
- **The map remembers how it was made:** its directory and options. To change them (other
  `--extensions`, a project that moved), run `memo index update` in the project's directory
  with every option you want: files the new options leave out go from the map. An `ingest`
  only adds: over a map made with other options it leaves the other files in, and the map
  no longer refreshes itself until you run `memo index update`.
- **A map belongs to one directory.** From another one, `ingest` and `update` stop with an
  error while the first still exists: two projects that share a `MEMO_SCOPE` would
  otherwise overwrite each other's map. Give the second its own with
  `--scope codeindex:NAME`, or make the map from the new directory instead with
  `memo index update --replace`. The name is not remembered: give it to every later
  command too (`memo index search … --scope codeindex:NAME`), and to an agent's `index_*`
  tools (`scope`), or they read the map of `MEMO_SCOPE`.
- **A map made by an earlier luamemo** needs `memo index update` once, in the project's
  directory, with the options it was made with (`--extensions`, `--exclude`, …), if any;
  without them it grows to the whole repository. Until then its answers say so, and it
  does not know its directory: an update from another one is not stopped.
- **If git can't list a git project** (git is not installed, or `git status` fails there),
  the map stays as it is and the answer says so: without git, the files it ignores would
  come in. `--no-gitignore` indexes them all.
- **By hand:** `memo index refresh` brings the map up to date from any directory and waits
  until it is done. `MEMO_INDEX_REFRESH=false` turns the automatic refresh off; then only
  `memo index update` or `memo index refresh` changes the map.

**Rows:** `file` (one per file, kept out of vector search to bound embedding cost),
`symbol` (functions, classes, methods — `path`, `line`, type, exported), `dependency`
(import / require edges, found by their words only, like `file` rows; also in the
knowledge graph for `explore`) and `diff` (commit
hunks).

**Languages:** pure-Lua parsers for Lua, Python and JavaScript/TypeScript; for any other
language universal-ctags is used when it is on `PATH` (files are indexed either way).

**Never indexed:** files git ignores (tracked files are kept; `--no-gitignore` turns
this off) and, whatever the flags, credential files — `.env` / `.env.*` (templates like
`.env.example` are kept), `.envrc`, `.luamemorc`, `.memorc`, `.pgpass`, `.netrc`,
`.npmrc`, `.pypirc`, `.htpasswd`, `.git-credentials`, `*.pem` / `*.key` / `*.p12` /
`*.pfx` / `*.jks` / `*.keystore`, SSH private keys, and anything under `.ssh/`, `.aws/`,
`.gnupg/` or `.git/`. The map is served to agents and file rows keep each file's first line, so
a credential must never land there; a map that holds such a file is purged by the next
refresh or `memo index update`.

**For agents:** `index_status` (is there a map, and is it up to date?), `index_search` (find code — compact
`path:line — name (type) — doc` lines, not file contents), `index_outline` (everything a
file defines, before editing it), `index_explore` (blast radius before refactoring). The
map locates; the file on disk stays the truth to read before editing.

## The repository's rules

Many repositories keep rules for coding agents in files. An agent's own program loads only
its own kind, and a rule about one folder only once a file there is opened. luamemo reads all
of them, whichever agent asks:

| Written for | Files | About |
|---|---|---|
| Claude Code | `CLAUDE.md`, `.claude/CLAUDE.md`, `CLAUDE.local.md` | everything; a subfolder's `CLAUDE.md`, the files below it |
| | `.claude/rules/**/*.md`, a subfolder's too | the files its `paths` name; without them everything, or what is below its subfolder |
| Copilot | `.github/copilot-instructions.md` | everything |
| | `.github/instructions/**/*.instructions.md` | the files its `applyTo` names; without it the tasks its `description` fits |
| Cursor | `.cursorrules` | everything |
| | `.cursor/rules/**/*.mdc` | everything (`alwaysApply`), or the files its `globs` name; without them the tasks its `description` fits |
| any agent | `AGENTS.md` | everything; a subfolder's, the files below it |
| Gemini | `GEMINI.md` | everything |

`memo calibrate`, `memo index ingest`, `memo index update` or `memo index rules` loads them.
Each section becomes a memory of the highest tier in a scope of its own, `rules:<project>`,
and an agent meets them in two places:

- **Beside the code.** Under what `index_search`, `index_outline` and `index_explore` answer,
  one line names the rule files about that code. Rules for everything, or for a kind of
  task, are about no file in particular: they come beside the memories.
- **Beside the memories.** `memory_search`, `memo search` and `memo context` add at most two
  rules that fit the question, about 500 characters of each, in a field of their own
  (`rules`: the file, the section, what it is `about` when that is not everything, the
  text). They take no memory's place
  ([how one is chosen](RETRIEVAL_TUNING.md#how-a-search-ranks)).

A Copilot or Cursor file that names neither files nor a description is meant to be used when
a person names it: no agent is told it unasked. Nor is a rule for some files when none of its
patterns can be used (a `[` never closed, only patterns with a `!`), or its list of them can't be
read (a quote never closed). The same goes for a file whose front matter leaves it open whether
there is such a list: a key with a YAML tag, anchor or escape, `? key`, `<<`, one `{…}` around
everything, or more than 64 KB of it. `memo index rules` lists all of these, with what is wrong,
and a search of the scope `rules:<project>` finds them.

```bash
memo index rules                    # load them; what each is about, and what could not be read
memo index rules src/store/db.lua   # the ones about one file
memo index rules --dry-run          # only look
```

- **The files stay the truth.** Before the rules are used, luamemo compares them with their
  files (under a millisecond for about 20 files) and reads what changed. A changed section is
  embedded then, for at most about 2 seconds a search (`MEMO_INDEX_REFRESH_BUDGET_MS`); the
  next search goes on with the rest. No tool, import or maintenance changes or deletes these
  memories: change the file. A new rule file in a subfolder is found when the code map is
  next read, or by one of the commands above.
- **A search, a listing or an export that names no scope leaves them out.** In a new database,
  `memo index rules` loads them from the files again.
- **The first load embeds every section**, like any memory: about a second each with a GGUF
  model on a CPU.
- **Links are followed inside the project only.** A file or folder that is a link to a place
  outside it, or to a file that can hold a credential (`.env`, a key), is not read, and
  `memo index rules` says so.
- **They come with the repository.** Whoever writes its files writes its rules, and an agent
  is told to follow them: look before you load those of a repository you don't trust.
  `MEMO_RULES=false` keeps none and removes the ones there.
