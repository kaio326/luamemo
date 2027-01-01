# Claude Code hooks and the VS Code plugin

Besides MCP, luamemo plugs into the agent's own events: the brief at session start,
what you type reaching memory, conversation saved before compaction, no file memory
beside luamemo, and a question before a command or write that names a luamemo database.
A memory written in `session:<id>` is invisible to the next session;
`memory_promote` folds a session scope into one summary in a long-term scope at the end
— see [SESSION_CONTINUITY.md](SESSION_CONTINUITY.md), which also lists the conventions
for capturing a conversation (scopes, kinds, dedup per kind).

## Claude Code

With the luamemo plugin the SessionStart, UserPromptSubmit and PreToolUse hooks are
already on. Without it, **`memo calibrate` sets everything up** (its last phase;
`--no-agent` skips it) — or run `memo agent install` yourself:

- it copies the hook scripts to `<data dir>/hooks/claude/` — `~/.local/share/luamemo/`
  unless `XDG_DATA_HOME` is set; a path an upgrade does not move — and merges them into
  `~/.claude/settings.json`: your other hooks and settings stay, in their order, a second
  run changes nothing, a symlinked file is written through and keeps its mode, and the
  original is copied once to `settings.json.luamemo-bak`;
- it writes a marked block into `~/.claude/CLAUDE.md` that tells the agent luamemo is its
  memory;
- it moves the project's Claude Code memory notes (`~/.claude/projects/<project>/memory/*.md`)
  into luamemo as memories (`memo agent import-notes` alone; a note edited since its
  import updates its memory), leaving the originals and your old `MEMORY.md` in
  `memory-archive-DATE` (a name already there is never overwritten) and `MEMORY.md` as a
  pointer — and nothing moves while a note cannot be read;
- `--with-transcripts` also wires the two capture hooks below; they stay wired on later
  runs until `memo agent install --no-transcripts` (capture hooks you wired by hand to a
  checkout's `hooks/claude/` scripts are recognised and moved to the installed copies).

**After an upgrade of luamemo, run `memo agent install` again**: the copied scripts are
not renewed by themselves. The session brief says so when a hook is new, or its copy is
gone or older than the installed luamemo. It says nothing about a hook you took out of the
settings yourself, but `memo agent install` puts every hook back: take that one out again
afterwards.

`memo agent status` shows everything that is installed, missing or stale (`memo doctor`
too). `memo agent uninstall` removes the hooks, the block and the script copies — not the
imported memories, the backup, the archive or the `MEMORY.md` pointer (to get Claude
Code's file memory back, move the archived notes back and delete that `MEMORY.md`).
Without `~/.claude` (no Claude Code) `memo agent install` does nothing. The guard also
honours `$CLAUDE_CONFIG_DIR`.

### The hooks

- **SessionStart** (`hooks/claude/session_start.sh`; the plugin's `hooks/hooks.json` and
  `memo agent install` both run it): injects `memo brief` — how many memories, whether a
  code map exists, what waits for the org admin, whether these hooks are behind the
  installed luamemo — so the agent knows what it can draw on without being asked.
  (Clients without hooks get the same text from the `memory_brief` tool; the server's
  instructions tell the agent to call it when the brief isn't in its context already.)
- **UserPromptSubmit** (`hooks/claude/user_prompt.sh`): sends what you type — with the
  assistant's last message, for context — to `memo sense` in the background, so a
  correction, a praise or a standing rule ("always …", "from now on …") reaches memory
  without the agent having to remember to call `memory_sense`. A prompt the harness
  submits on its own (a subagent's hand-back, a task notification) is skipped, and the
  blocks it adds beside your words (a `<system-reminder>`, the file the IDE has open)
  are removed: only what a person typed is a signal ([LEARNING.md](LEARNING.md)). The
  sensing never delays the prompt; a project without a `.luamemorc` stores nothing. Most
  prompts cost almost nothing (the patterns find no signal, and no model is loaded); one
  with a correction, a command or a praise loads the embedder in that background process
  to find the memory it is about — with the in-process EmbeddingGemma 2 about 0.7 s and
  420 MB, for a moment. Measured on 299 typed prompts over 49 days: 15 % of them, about
  one a day. (Prompts shorter than 8 characters are not sensed.)

  **The nudge** (`MEMO_SENSE_NUDGE`, off by default). Each prompt in a luamemo project
  waits for one `memo nudge`, about 35 ms (memo's start-up), with the setting on or off;
  off, it prints nothing. On, it checks the prompt in pure Lua without a model — a short
  one too ("yes"): when it approves a proposal at the end of the agent's last message, or
  states a rule, a fact or a reference (asking doesn't count), the agent is given one
  line, unseen by you: this message may settle something worth keeping, so save the
  result with `memory_write`. The agent decides whether there is anything to save. About
  half of typed prompts get the line, at about 40 tokens each: about 22 a prompt on
  average (`memo nudge --why` shows what the check found). Each check is recorded by a
  memo started detached, never its text, and `memo usage` says how often the line was
  given and what the agent wrote after it.
- **PreToolUse** (`hooks/claude/block_file_memory.sh`, matcher `Write|Edit|NotebookEdit`):
  in a project that has a `.luamemorc`, a write under `~/.claude/projects/*/memory/` is
  denied with a pointer to the luamemo tools — Claude Code's own file memory is invisible
  to luamemo's search, brief and learning. Projects without luamemo keep it.
- **PreToolUse** (`hooks/claude/guard_live_db.sh`, matcher `Bash|Write|Edit|NotebookEdit`),
  in every project: a command or a file write that names luamemo's data directory or
  anything in it asks you first — the directory itself (`rm -rf <dir>`, `<dir>/*`,
  `find <dir>`, `ls <dir>`), a database, a backup. The directory counts written out
  (`$XDG_DATA_HOME/luamemo`, else `~/.local/share/luamemo`), as any path ending
  `.local/share/luamemo` (`~/`, `"$HOME"/`, `${HOME}/`, another home) or through
  `XDG_DATA_HOME` in any form (`"$XDG_DATA_HOME"/`, `${XDG_DATA_HOME:-…}/`). A file named
  like a project's database (`<name>-<8 hex digits>.db`, `-wal`, `-shm`) counts anywhere.
  Let through: a path that holds `/eval-data/<name>` (luamemo's `eval-data/` holds
  benchmark databases; not `eval-data/` itself) in a command of plain words only —
  letters, digits, `_ . / = ~ -` and spaces, one line, no `..` — so
  `MEMO_DB=~/.local/share/luamemo/eval-data/x.db luajit eval/golden_run.lua` passes, and a
  command with `$`, quotes, a pipe, `;`, `&`, a glob or brackets (the shell's ways to build
  another path) asks. A name ends where the path does, and at a space, a quote or
  `; | & < > ( )` (`luamemo-website`, `x.dbfoo` are other names). It is there to stop an
  agent naming a live database by accident (the incident's shape), not a sandbox: it reads
  the command's text, so a path built at run time — by the shell or by a program given an
  `eval-data/` path —, a relative one after `cd`, `./` inside the path or a link to the
  directory are not seen. Only `memo` and the MCP server open
  those files:
  an agent's ad-hoc command that names one can destroy it — on 2026-12-02 one made a live
  database a script's argument, and the script truncated it. The reason it gives says what
  to use instead (`memo`, or a copy from `memo backup`); you can still say yes.
- **PreCompact** and **PostToolUse** (`hooks/claude/pre_compact.sh`, `post_message.sh`;
  wired by `memo agent install --with-transcripts`): save the last messages of the
  conversation into `session:<session id>` before Claude Code compacts the context, and
  at most every 5 minutes while it works (`MEMO_HOOK_COOLDOWN_SECS`).

The hooks need `jq` and `memo` (found through `$MEMO_BIN`, the folder the scripts sit in,
or `PATH`), with `_save.sh` and `_project.sh` beside them (without them a hook does
nothing, silently), and never block or fail the session. Anything in the conversation
that looks like a credential is stored as `[redacted]`, as in every memory.

## VS Code

`memo calibrate` installs the luamemo agent plugin (or run **Chat: Install Plugin From
Source** with `https://github.com/kaio326/luamemo`): the `luamemo` agent (checks the
connection, loads context on request, writes decisions, relays feedback) and the
`session-memory` skill. Add `"chat.mcp.autoStart": true` to VS Code's settings so the
server starts with VS Code. The workspace entry calibrate writes in `.vscode/mcp.json`
starts `memo mcp --project ${workspaceFolder}`: the project's own settings and database.
