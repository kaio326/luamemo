# luamemo

**Private, local memory for AI agents — an MCP server.**

Coding agents forget: a new session starts cold, compaction drops the decisions
that mattered, another machine knows nothing. luamemo gives your agent a memory
that lives on your computer. The agent writes down decisions, facts and plans as
it works, and finds them again in later sessions — through the
[Model Context Protocol](https://modelcontextprotocol.io/), so Claude Code,
VS Code (Copilot agent mode), Cursor, Claude Desktop and other MCP clients can
use it. The `memo` command-line tool sets it up and keeps the decisions that
belong to people: settings, backups, which devices join your team's memory and
which knowledge the team shares.

- **Nothing to run, nothing to sign up for.** Each project's memory is one
  SQLite file in your home directory. No database server, no Docker, no account,
  no telemetry.
- **No credentials in config files.** API keys live in an encrypted vault; the
  agent can use them without ever seeing them, and settings refer to them by name.
- **Small.** LuaJIT and two system libraries (SQLite, libsodium) — on Linux,
  macOS, and Windows through WSL.

[Quick start](#quick-start) · [What it does](#what-it-does) · [Install](#install) ·
[Connect a client](#connect-a-client) · [Documentation](#documentation) ·
[Benchmarks](#benchmarks)

---

## Quick start

```bash
# Debian / Ubuntu / WSL (other systems: see Install)
sudo apt install luajit luarocks libsqlite3-0 libsodium23 jq git
sudo luarocks install luamemo

cd ~/code/my-app
memo calibrate
```

`memo calibrate`, run once per project:

1. picks the best embedder that **answers a real embedding on this machine** — a
   running Ollama or TEI, or the in-process GGUF model ([EMBEDDERS.md](EMBEDDERS.md)).
   When none of them is set up, it offers the static embedder's model (pure Lua,
   14.6 MB — 7.5 MB on a machine with under 1 GiB free — asking before it downloads)
   rather than settling for hash;
2. creates the project's database (`~/.local/share/luamemo/my-app-<checksum>.db`)
   and records it in the project's `.luamemorc`, which it keeps out of git;
3. reads what the project already knows into memories — ADRs, the README, `ARCH:` /
   `DECISION:` comments, architectural commit messages — and loads the repository's
   rules for coding agents (`CLAUDE.md`, `AGENTS.md`, …), which follow their files;
4. writes the MCP entry for the clients it finds (VS Code, Cursor, Claude Desktop;
   asking first) and installs the VS Code agent plugin (`--no-mcp` and `--no-plugin`
   skip these);
5. if Claude Code is installed, runs `memo agent install`: its hooks, a luamemo block
   in `~/.claude/CLAUDE.md`, and the project's Claude Code memory notes moved into
   luamemo ([HOOKS.md](HOOKS.md); `--no-agent` skips it).

Then:

```bash
memo ping           # SQLite, libsodium, the database, the embedder — PASS / FAIL each
memo index ingest   # optional: the codebase map behind the index_* tools
```

Open your agent and ask what it remembers about the project. From there it
searches and writes on its own — the tool descriptions tell it when.

---

## What it does

- **Remembers across sessions.** The agent writes memories — a title, a body, a
  `kind` (`decision`, `fact`, `plan`, …), tags — into a **scope** (`repo:my-app`,
  `user:me`, …) and searches them later. Search blends exact vector similarity with
  full-text ranking, weighted by importance and age. A question that names a time
  ("last week", "in June") favours memories from then, and one about a period still
  running ("this month", "recently") puts the newest first. A near-duplicate write
  merges into the memory it repeats.
- **Keeps itself tidy.** Memories sit in tiers (ephemeral, working, consolidated,
  core). In the background, never inside the agent's calls, luamemo promotes what
  proves useful, folds related notes into summaries and lets stale scratch fade —
  archiving before it deletes anything ([USAGE.md](USAGE.md#how-memory-stays-tidy)).
- **Maps your codebase.** `memo index` turns a repository into searchable files,
  symbols, imports and commit diffs, so the agent finds *where* code lives before
  grepping ([USAGE.md](USAGE.md#codebase-index)).
- **Brings up the repository's rules.** What `CLAUDE.md`, `AGENTS.md`, and the rule
  folders of Claude Code, Copilot and Cursor say is kept in step with the files, and
  the rules that fit come with a search and with the code they are about, whichever
  agent asks ([USAGE.md](USAGE.md#the-repositorys-rules)).
- **Knows what is true now.** Facts that change — a rule, a version — are kept with
  validity windows; a search returns the current value beside the memories
  ([KG.md](KG.md)).
- **Learns from use (opt-in).** Corrections, standing rules and praise the agent
  relays train a per-scope reranker, promoted only when it measurably helps
  ([LEARNING.md](LEARNING.md)).
- **Uses secrets without seeing them.** API keys are stored encrypted; the agent makes
  HTTP requests with the key filled in server-side and gets only the response
  ([SECRETS.md](SECRETS.md)).
- **Shares with your team, on your network.** One instance can serve as the org's
  central on your LAN or VPN: protected directives, reviewed knowledge proposals,
  read-only offline replicas, devices paired by key and a spoken code — no passwords
  ([FEDERATION.md](FEDERATION.md)).

---

## Install

| | Version | For |
|---|---|---|
| LuaJIT | 2.1 | running luamemo; its FFI loads the two libraries below |
| SQLite (`libsqlite3`) | 3.35 or newer, with FTS5 and JSON (the usual builds) | the databases |
| libsodium | 1.0.18 or newer | the vault, device keys, the federation channel |
| luasocket (luasec for `https://`) | | embedder and API calls, federation |
| bash, jq, git | jq 1.6 or newer | `memo` and `memo calibrate` |

Optional: [universal-ctags](https://github.com/universal-ctags/ctags) (code-map
symbols for languages beyond Lua, Python and JS/TS), and for the in-process GGUF
embedder either nothing (`memo gguf install` downloads the release's prebuilt runtime
for Linux x86_64 and macOS arm64, checked against a checksum the rock ships) or a C
toolchain + cmake to build it (`gguf/build.sh`). The static embedder needs only its
model: `memo model install` (14.6 MB, or 7.5 MB with under 1 GiB free; checked the same way).

| System | Packages |
|---|---|
| Debian, Ubuntu, WSL | `sudo apt install luajit luarocks libsqlite3-0 libsodium23 jq git` |
| Fedora | `sudo dnf install luajit luarocks sqlite-libs libsodium jq git` |
| macOS (Homebrew) | `brew install luajit luarocks sqlite libsodium jq` — Homebrew's LuaRocks is for Lua 5.4: install the rock with `luarocks --lua-version 5.1 --lua-dir "$(brew --prefix luajit)" install luamemo` (luamemo finds Homebrew's libraries itself) |
| Windows | WSL (Ubuntu), then as above. Keep the data on the Linux side (the default): a database on a Windows drive (`/mnt/c/…`) works but is about 47× slower. |

Then install the rock — system-wide or for your user only:

```bash
sudo luarocks install luamemo          # or: luarocks --local install luamemo
sudo luarocks install luasec           # only for https:// embedders and APIs
memo ping                              # (--local: ~/.luarocks/bin on your PATH)
```

`memo ping` says which copy of each library it loaded and its version
(`MEMO_LIB_SQLITE3` / `MEMO_LIB_SODIUM` point at another copy).

---

## Connect a client

Every client gets the same entry — `memo`, with `mcp` — and nothing secret:

```bash
claude mcp add luamemo -s user -- "$(command -v memo)" mcp   # Claude Code (or its luamemo plugin), once for every project
memo mcp --print-config                                       # the entry for any other client
```

The server works on the project's database: the nearest folder upward from where the
client starts it that holds a `.luamemorc` (or `--project PATH`). It offers **27
tools** — search, write, recent, update, delete, maintenance, learning, the codebase
map and the vault — and sends every client its usage rules (start with the brief,
search before answering, write as you go, never ask for a secret in chat).
`MEMO_MCP_TOOLS=core` keeps it to the 16 everyday tools (about 11 KB of definitions
instead of 16 KB). Each client's config, the tools' parameters and the protocol
versions: [mcp/README.md](mcp/README.md).

---

## Documentation

| Read | For |
|---|---|
| [USAGE.md](USAGE.md) | where your data lives, backups, how memory stays tidy, every `memo` command, settings, the codebase map |
| [mcp/README.md](mcp/README.md) | the MCP server: each client's setup, the tools, the protocol |
| [HOOKS.md](HOOKS.md) | Claude Code hooks and `memo agent install`, the VS Code plugin |
| [EMBEDDERS.md](EMBEDDERS.md) | choosing and switching embedders (hash, static, in-process GGUF, Ollama, TEI, hosted APIs) |
| [RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md) | how a search ranks, and the levers that improve it |
| [LEARNING.md](LEARNING.md) | learning from use: the usage log, signals, the learned reranker |
| [KG.md](KG.md) | the knowledge graph: facts with validity windows |
| [SESSION_CONTINUITY.md](SESSION_CONTINUITY.md) | carrying a session's work into the next one |
| [SECRETS.md](SECRETS.md) | the vault and `secret_execute` |
| [FEDERATION.md](FEDERATION.md) | team memory: roles, pairing, directives, proposals |
| [SETTINGS.md](SETTINGS.md) | every setting, its default and meaning (generated from the code) |
| [eval/README.md](eval/README.md) | the benchmarks and how to run them on your machine |
| [CHANGELOG.md](CHANGELOG.md) | what changed in each version (upgrading from 0.4: the 0.5.0 entry) |

**Security in short:** memories stay in files only you can read (0700 / 0600), and
luamemo connects only where you point it — no telemetry. A project's `.luamemorc` that
memo didn't write is ignored until you trust it (`memo config trust`). HTTPS is always
verified; luamemo's HTTP calls never follow a redirect, and a download it checks against
a SHA-256 follows only HTTPS ones. Model weights are data: a model luamemo
lists comes from its own GitHub releases, checked against a SHA-256 the install ships,
and any model file is read by a parser that checks every size and offset before using
it. The codebase map never stores credential files. Bulk deletes over MCP need a confirmation token. Team memory stays on your LAN
or VPN, key-paired and end-to-end encrypted.

---

## Benchmarks

Does the memory that answers the question come back in the top k? Measured with
`memo eval run` on four public conversational-memory benchmarks and a project-specific
one (retrieval only; no generated answers are scored). R@1 / R@5 / R@10, luamemo 0.5.2
in October 2026 — ConvoMem re-measured in November 2026 with the unreleased code after
0.5.4, in which a period that is still running ranks the newest first; static, and hash's
LoCoMo, MemBench and LongMemEval `_s` (its search blend became 0.5 / 0.5), in December 2026:

| Benchmark | hash (pure Lua) | static, potion-base-8M (pure Lua) | EmbeddingGemma-300M (in-process GGUF) | nomic-embed-text (Ollama) | bge-m3 (TEI) |
|---|---|---|---|---|---|
| Project personalization (36 questions) | 58.3 / 88.9 / 94.4 | 61.1 / 80.6 / 94.4 | 94.4 / 100 / 100 | 80.6 / 100 / 100 | 94.4 / 100 / 100 |
| LongMemEval, oracle (500) | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| LoCoMo (1,986) | 45.7 / 69.0 / 82.6 | 49.1 / 73.7 / 84.5 | 59.0 / 84.6 / 93.1 | 53.2 / 79.3 / 88.4 | 58.5 / 84.6 / 92.3 |
| ConvoMem (2,478) | 82.9 / 96.5 / 96.5 | 82.4 / 96.5 / 96.5 | 91.8 / 96.5 / 96.5 | 90.9 / 96.5 / 96.5 | 92.5 / 96.5 / 96.5 |
| MemBench (8,500) | 42.8 / 73.0 / 83.8 | 51.7 / 81.2 / 89.7 | not measured | not measured | not measured |
| LongMemEval `_s` (500) | 55.2 / 73.8 / 83.2 | 71.8 / 90.8 / 94.8 | not measured | not measured | not measured |

- **The embedder is the dominant lever.** EmbeddingGemma, which runs in-process with
  no service, comes within a point of bge-m3's R@1 and cuts LoCoMo's miss rate (the
  right memory not in the top 10) from 17 % with hash to 7 %.
- **R@1 is where the context goes.** A conversational memory here is a whole session,
  about 2.2 KB; a miss costs the agent about 22 KB on LoCoMo before its own fallback.
- **The oracle set is easy:** it holds only the sessions with the answer.
- **Search time is linear in the memories in scope:** 5 ms at 1,000, 75 ms at 20,000
  and 297 ms at 100,000 (median, 768-dimension vectors).

Miss rates, bytes to the right memory, the code map against grep, what luamemo sends
before the first search, and how to measure it on your machine (`memo eval run --tier
standard`): [eval/README.md](eval/README.md).

---

## How it works

```
  MCP client ──stdio──▶ memo mcp ──▶ mcp/server.lua ─┐
                                                     ├─▶ luamemo (Lua) ──FFI──▶ SQLite file (WAL)
  you / hooks ────────▶ memo (bash) ─────────────────┘        │        └─FFI──▶ libsodium
                                                              └──▶ embedder: in-process (hash, static, GGUF) or HTTP
  org central ◀──encrypted channel (LAN/VPN)──▶ memo serve
```

- **Storage:** one SQLite file per database through LuaJIT's FFI — memories with their
  float32 vectors, an FTS5 full-text index kept in step by triggers, the knowledge
  graph, feedback, learned weights, the vault.
- **Search:** the exact vector top-N plus the full-text top-N, blended and weighted by
  importance, age and tier, then an optional reranker
  ([RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md#how-a-search-ranks)).
- **Writes:** embedded, checked for a near-duplicate in the scope (merged by default),
  scanned for stated preferences and, with feedback on, checked for an existing memory
  a search should have found. A database
  holds one embedding space.
- **The Lua API is internal.** The CLI, the MCP server, `memo serve` and the
  maintenance are built on it; programs use `memo` or MCP, which carry every
  capability.

---

## Why this exists, and where it's going

AI coding agents lose context constantly: sessions crash or grow too long, compaction
drops the decisions that mattered, a new device means starting over, and cloud memory
services don't survive offline work or an organization's rules about where data goes.
luamemo makes the chat transcript **disposable**: the agent keeps durable decisions and
facts in a file on your machine and searches them on demand.

The long-term goal is a memory backbone for **organization-wide agent collaboration**:
a shared store of a project's design principles, decisions and conventions, kept
current from the whole team's work. The next concrete application is **automated code
review** by an agent that knows *why* an abstraction exists and which conventions the
team agreed on. Ideas and collaboration are welcome in
[GitHub Issues](https://github.com/kaio326/luamemo/issues).

**Known issues:** none open right now; fixed ones are in the [CHANGELOG](CHANGELOG.md).

---

## License

MIT. See [LICENSE](LICENSE). What comes from others' work — a Unicode table, a JSON module — and what luamemo
downloads on request (the models it lists, the GGUF runtime, the benchmark datasets):
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
