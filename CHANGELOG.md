# Changelog

## [Unreleased]

For people using luamemo: a code map that keeps itself current (run `memo index update` once per mapped project), two
changes to search (importance breaks near-ties; a period still running ranks the
newest first), the README as a short landing page, a clearer `memo config unset`, settings files kept away from
memo's internal variables (a security fix), a linked `~/.luamemorc` kept on every macOS; and, from plan Phase 3, the
same-memory threshold measured per embedder (0.90 for hash), a clearer `memo usage`, background maintenance that
yields to the agent and stops a model on time (and runs detached under Debian's LuaJIT too), a language model
prompted in its own chat format, no original deleted on a summary that reverses it, and no summary made of the
prompt's placeholder; and, from plan Phase 4, Granite models prompted in their own format and a thinking model such
as Qwen3.5 prompted with thinking off, as their templates do; and, after a database was destroyed (below), daily
checked backups, a hook that asks before an agent's command names a luamemo database, and a damaged database that
says so; and, from plan Phase 5, a static embedder in pure Lua (`MEMO_EMBEDDER=static`, `memo model install`), search
with the hash embedder weighing meaning and words equally (0.5 / 0.5, measured better than 0.7 / 0.3), and a
`memo doctor` that reports an embedder that doesn't answer instead of stopping; and, from plan Phase 1, feedback
sensing that reads only what a person typed, an optional one-line reminder to save when a prompt settles
something, and no more rules stored by keyword; and a crafted model file or a crafted vector in a database that can
no longer crash luamemo (a security fix); a save that fails now says so instead of being answered as stored, and the
database's `-wal` file is folded back as it should be; one strict JSON reader for every machine, in place of two
libraries that could lose or change data; secrets redacted however deep they lie in a memory's metadata (a security fix);
and, from plan Phase 6, the static embedder's model in half precision or
8 bits, picked by `memo calibrate` for the machine's free memory, and the first parts of an engine of luamemo's own
that computes what llama.cpp computes; and, from plan Phase 8, that engine writing the summaries with gemma-4-E2B,
when you choose that model and install it and, with `memo nn install`, the engine's C kernels. The entries marked
"(development)" or "(tests)", and the eval runners' shared helpers, are development tooling.

- **Fixed (security): a crafted model file or a crafted vector in a database could crash luamemo.** LuaJIT keeps
  the type of each of its values in the spare bits of a NaN ("not a number"). A float read straight from a file or
  a C library is a value of another type to Lua when it is a NaN whose spare bits are set a certain way: nil, a
  boolean, a string, or a table made from the file's bytes, and arithmetic on the last kinds crashes the process.
  Three places read floats that way, each reproduced: a Model2Vec folder for the static embedder (the embed
  crashed), one vector in a database (every search crashed; a database adopted or copied from elsewhere could hold
  it), and a GGUF embedding model whose weights are such NaNs (llama.cpp carries them through to its output, so the
  embed crashed). Now every such float is looked at as bits before it becomes a Lua number
  (`luamemo/native/floats.lua`), and the number is made from the bits that were looked at, read once: a file
  rewritten while luamemo has it mapped cannot change a value between the check and its use (reproduced: the embed
  after such a rewrite crashed). A static model's row holding a NaN or an infinity makes the embed that uses it fail
  with a reason, each time a text uses the row; a stored vector holding one is no vector (it gets no meaning score; its words still match), and
  a model that gives one makes that embed fail. `memo import` did not crash (the vector was written again, which
  turned such a value into 0); now such a vector is not reused and the memory is embedded here. Federation was
  safe: vectors travel as JSON numbers. Numbers stored in SQLite are safe too: it returns a stored NaN as NULL (now
  tested). A search costs no more (measured over 20,000 vectors of 768 values).

- **Fixed: a memory that could not be saved could be reported as saved, and the database's log could grow very large.** luamemo
  stores a memory with a statement that gives the new row back, and stopped reading at that row. SQLite then finishes
  the write without telling anyone how it went: if the last step failed (a full disk, for one), the memory was
  answered as stored and was not there. The same shortcut skipped SQLite's habit of folding its `-wal` file back into
  the database every 1,000 pages, so while an MCP server kept the database open that file grew until some other kind
  of write (a delete, for one) folded it back: 216 MB after 3,000 memories in a row, in a test. Now every write is run
  to its end, its error is reported, and the log is folded back as
  SQLite means it to be (about 4 MB in the same kind of test). Nothing to do: a log that has already grown is folded in
  after the next write, and its file goes when the last program using the database closes it.

- **Fixed: JSON was read differently from one machine to the next, and data could be lost or changed.** luamemo used
  the `lua-cjson` library where a new enough one was installed, and a bundled one (dkjson) elsewhere. The bundled one
  read the first value of a text and ignored the rest: `memo import` of a file with two memories on one line stored
  the first, lost the second and reported no error. lua-cjson could not tell an empty list from an empty object: a
  memory's metadata `{"refs": []}` was stored as `{"refs": {}}`. Now luamemo has one JSON reader and writer of its own,
  plain Lua, the same everywhere. It is strict: text after the value, a missing or extra comma, a comment, `NaN` or a
  broken escape is an error with its place, and an empty list stays a list. A byte order mark at the start of a text, which
  some Windows programs write and the bundled library skipped, is an error too: save the file without one. A `null` where
  an embedding or model server's answer should have something is reported as a bad answer. Inside a vector it was stored
  as 0, so the memory was not found by its meaning; now such a memory is stored without a vector (found by its words
  only) and the answer warns of it. The same goes for a number written as a text (`"0.12"`, which was accepted) and one
  too large for a 32-bit float. Whole numbers are written with
  every digit up to 2^53 (14 digits before). It never read a value differently from lua-cjson in 1.8 million random texts. Against the
  bundled library it reads 2 to 4 times as fast (numbers of 17 digits 1.3 times) and writes 6 to 30 times as fast;
  against lua-cjson it reads in 2 to 4 times the time (17 digits: 6 times; 20 memories in 0.1 ms) and writes faster.
  Metadata that was stored with `{}` for a list stays as it is. `lua-cjson` is no longer used: nothing to do, and it can
  be uninstalled if nothing else needs it.

- **Fixed (security): some secrets in a memory's metadata were stored in plain text.** What looks like a credential is
  stored as `[redacted]`, but in metadata only down to 17 objects and lists in one another; a key below that was kept as
  it was. So was a password that only the name of its field gives away (`{"password": "…"}`), and a key used as a field's
  name. Now all of it is looked at, by the same rule as a memory's text. And metadata nested about 1,000 deep, or tags
  given as such an object, were stored, after which every search that found the memory failed. Now metadata may have at
  most 16 objects and lists in one another and tags must be a list of words: a memory with anything else is refused with
  the reason, by every tool and `memo import`. `memo org sync` and `memo org adopt` copy such a memory without the field
  in question and say how many they left out. Memories already stored are not changed: if you kept passwords in metadata
  fields, replace them (`memory_update`) and keep them in the vault (`memo secret-store NAME`) instead. Do that before
  you delete a database you copied with `memo org adopt`: in the copy they are `[redacted]`, and the command now says so.

- **Fixed: an embedding server at a bare IP address could not be used for many memories at once.** For each text of a
  batch luamemo asked the network for the name of the address (`http://192.168.1.20:8080/…`). Where it has none, which
  is usual at home and in small offices, that took 5 seconds and the text was refused with "DNS failed": `memo import`,
  writing several memories at once and the code map failed, while saving a single memory worked. Now the address is used
  as it is. Servers on the same computer and those given by name were not affected. Nothing to do but repeat what failed.

- **Fixed: the `cross_encoder` reranker never worked.** The servers it is for (Hugging Face TEI, Cohere, Jina) number
  the memories they are sent from 0, luamemo from 1. An answer for all of them was refused, and the search kept its own
  order without a word; an answer for only some moved the wrong memories up. Now the numbers are converted, and any
  reranker that fails is reported on stderr (the MCP client's log). If you set `MEMO_RERANK_ADAPTER=cross_encoder`, your searches are reranked
  from now on. The documentation said that this reranker brings nothing with bge-m3: that came from runs in which every
  rerank had failed, and is replaced by a new measurement ([RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md)).

- **Changed: the `cross_encoder` reranker reads 6,000 characters of a memory, not 1,500.** On long memories it often did
  not see the answer, and with a good embedder it made searches worse than no reranker. Now it makes them clearly better:
  with EmbeddingGemma 2 the right memory comes first in 77.9 % of 493 questions of the LoCoMo benchmark, 62.9 % without
  it. Short memories take as long as before, long ones up to three times as long (1.7 s a search on an RTX 2060).

- **Changed: `MEMO_RERANK_ENABLED` is for searches of your memories only.** It also reranked `index_search` and
  `index_explore` (code, where no gain was measured), every one of `memo tune-weights`' hundreds of searches, and the
  lookups of `memo sense`.

- **Added: `memo calibrate --reranker URL` checks a rerank server of your own and switches it on.** It asks the server a
  test question, times it, and switches it on for all your projects only when the answer is right and takes at most 3
  seconds with long memories; a search then waits at most 10 seconds for it (`MEMO_RERANK_TIMEOUT_MS`, unless you set
  one: a shorter one is then the check's limit too). It sends `MEMO_RERANK_HEADERS`, the place of a key, only to the
  server that `MEMO_RERANK_URL` already names. luamemo ships no reranker: the server and its model are third-party
  software, used at your own risk, and every search of your memories sends it your question and up to 20 of them.
  Without the flag nothing changes.

- **Changed: `memo calibrate` no longer guesses from a project's folders that its memories are not in English.** A folder
  named `locales`, `i18n`, `lang` or `translations` made it prefer a TEI server over Ollama for that project. calibrate
  measures the computer, not the project: say it with `memo calibrate --multilingual` when it is so.

- **Fixed: `memo COMMAND --help` works for every command.** About twenty did not know it: some stopped with an error of
  the shell, `memo search --help` searched for the word, and `memo secret-delete --help` tried to delete a secret of that
  name. Each now prints its own usage and does nothing else, with every flag it takes and what the flag does.
  `memo delete ID` and `memo secret-delete NAME` followed by anything more (`--help`, say) are refused; they deleted.

- **Changed: `memo search` leaves out tier 0, the raw session notes, as its help, the guide and `memory_search` have
  it.** `--tier-min 0` shows them.

- **Added: the session brief says when an upgrade left Claude Code's hooks behind.** `memo agent install` copies the hook
  scripts, and an upgrade of luamemo does not renew the copies, so a new hook (the one that asks before a command names a
  luamemo database, for example) stayed off until somebody read `memo doctor`. The brief now names a hook that is new, or
  whose copy is gone or older than the installed luamemo, and the command that installs it. It says nothing where the
  hooks were never installed, or about a hook you took out of the settings yourself. `memo doctor` and `memo agent status`
  name the script of a hook that is not wired, and no longer say of one that was never installed that "its copy is gone".

- **Fixed (security): a project could run code of its own when `memo` was started through a link, or was a copied file.**
  With `memo` a symbolic link to a checkout's or a rock's file, or a copy of that file elsewhere, `memo mcp`, `memo doctor`,
  `memo agent` and `memo calibrate` asked LuaRocks where luamemo is installed, in the current folder, and LuaRocks runs the
  config file (`.luarocks/config-5.x.lua`) of the project it is started in (reproduced: a command from a cloned project's
  file ran). memo now follows the link to its own files and never starts LuaRocks. The `memo` LuaRocks installs and a
  checkout's own `cli/memo`, started by their real path, were not affected. A `memo` copied out of a LuaRocks tree other
  than `~/.luarocks`, `/usr/local` or `/usr` no longer finds that tree: link to `<tree>/bin/memo` instead (the message says so).

- **Fixed: `memo backup NAME` with a plain file name always failed** ("the copy failed its check"); a path with a `/`
  worked. `-h` after another flag is refused, by `memo import` too: it is no file's name.

- **Fixed: an https server that does not answer in time is reported as a timeout.** The message said `wantread`.

- **Changed (development): LongMemEval's numbers are not comparable with earlier ones.** The runner stored each session's
  id as its title, and in this set the ids of the right sessions, and only theirs, begin with `answer_`. Now every title
  is "Session", and the hash and static baselines were measured again (static, `_s`: the right session first in 71.8 % of
  the questions, not 72.6 %).

- **Added: the repository's rules for coding agents, kept in step with their files.** What a repository says to agents
  in `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `.claude/rules`, `.github/copilot-instructions.md`, `.github/instructions`
  and `.cursor/rules` is now kept as memories of the highest tier in a scope of their own (`rules:<project>`), and any
  agent meets it, whichever tool the file was written for: under the answers of `index_search`, `index_outline` and
  `index_explore` one line names the rule files about that code, and `memory_search`, `memo search` and `memo context`
  answer with at most two rules that fit the question, in a field `rules` beside the memories, each with the files or
  tasks it is `about` when it is not for everything. The memories, their order and their scores stay the same. The files
  stay the truth: a changed one is read again before the rules are used, and no tool changes these memories. A search, a
  listing and an export that name no scope leave them out. **Do once per project:** run `memo index rules`
  (`memo calibrate`, `memo index ingest` and `memo index update` do it too). It takes the place of the copies
  `memo calibrate` made of `CLAUDE.md`, `AGENTS.md`, `.cursorrules` and `.github/copilot-instructions.md` once and never
  updated, and removes them. `.aider.conf.yml`, `.copilot/instructions.md` and a `.cursor/rules` that is a file, not a
  folder, are not read any more; what `memo calibrate` kept of them stays as it is. `memo index rules PATH` lists the
  rules about one file; `memo doctor` and `index_status` say how many are kept and what could not be read;
  `MEMO_RULES=false` turns it off. Tried on 28 public repositories (230,000 files): every file got the same rules as by
  an independent YAML reader and git's own pattern matcher. More: [USAGE.md](USAGE.md#the-repositorys-rules).

- **Fixed: `memo calibrate` cut a README at the comments of its shell examples.** A line such as `# Debian` in a code
  block began a memory of its own, called after the comment. The next `memo calibrate` writes the sections right; a memory
  with such a title from an earlier one stays until you delete it.

- **Fixed: `memo agent install` could not import a memory note that begins with a byte-order mark,** or has a blank behind
  the `---` of its front matter: it was "unreadable".

- **Fixed (security): `memo index` printed file names and lines of code as they were.** A repository could hold escape
  sequences in them, which a terminal obeys: clear the screen, hide a line, write over another. Control characters are
  now printed as `?`, and a rule file with one in its name is not read.
- **Fixed: the code map left out `.github/`, `.gitignore` and every other path with `.git` in it.** It was meant to skip
  git's own directory only. The next refresh adds the missing files; there is nothing to do. `.git` itself is never
  read.

- **Added: the code map keeps itself current.** Nothing used to update it but `memo index update`, so an agent was sent
  to lines a function had left and never shown new code. Now `index_search`, `index_outline`, `index_explore` and
  `index_status`, and the same `memo index` commands, first compare the files with the map and index what changed.
  When nothing changed this adds about 17 ms (440 files). A big change is indexed for about 2 seconds
  (`MEMO_INDEX_REFRESH_BUDGET_MS`), the rest in the background, and the answer says how many files may still be out of
  date. A map remembers the directory and options it was made with, and is refreshed only by them (an `ingest` with other
  options over it only adds files, and the map then waits for a `memo index update`). From another directory, `ingest`
  and `update` stop with an error while the first still exists, so that two projects with one `MEMO_SCOPE` do not
  overwrite each other's map: `--scope codeindex:NAME` makes a second map, `memo index update --replace` takes this one.
  A refresh never empties a map: a directory that is gone or empty, or a git that stops answering, leaves it as it is,
  and the answer says so. `MEMO_INDEX_REFRESH=false` turns it off. **Do once per project:** run `memo index update` in
  the directory of a map you already have, with the options it was made with (`--extensions`, `--exclude`, …), if any;
  until then its answers say it can't refresh itself. New commands:
  `memo index refresh` (from any directory, until it is done) and `memo index outline <path>`. The session brief says
  whether the map keeps itself current.

- **Changed: updating the code map costs only what changed.** `memo index update` read every file on every run and
  embedded every symbol of a changed file again. Now a file whose size and times are the same is not opened, and only
  code whose text changed is embedded: one line added at the top of a 176-symbol file took 17 s and takes 56 ms (with
  embeddinggemma-2 on a CPU); with nothing changed, 233 ms became 13 ms. A second `ingest` embeds nothing either.
  LuaFileSystem is no longer used, installed or not: the files are always listed with `find` and `stat`. Excluded
  directories such as `node_modules/` are not entered at any depth, a binary file is opened once, and universal-ctags
  gets the changed files 20 at a time (200 Go files: about 1 s of process starts before).

- **Fixed: the code map kept import rows for ever.** They were never deleted, so each update of a file added its
  imports once more (8,263 rows here where 2,120 were right). The next `memo index update` removes them. Import rows
  are now found by their words alone, without a vector, and questions such as "which files require X" find the right
  ones first. A new or deleted file updates the imports that name it, and the imports of `pkg.lua` and
  `pkg/init.lua` no longer erase each other in the knowledge graph.

- **Fixed: `memo index update` no longer hides failures or deletes a map by mistake.** A symbol whose embedding failed
  was left out without a word until its file changed again; now the error is printed and the next update makes up for
  it. A project directory that is missing, or a file listing cut short, is an error; it could have deleted the whole map.
  Two updates at once wait for each other. `memo index update --dry-run` writes nothing (it ignored the flag and
  updated the map), an update with other options (`--no-symbols`, `--embed-file-rows`, …) goes over every file and no
  longer only over the changed ones, and a `memo index invalidate` that fails says so and removes nothing.

- **Fixed (security): git-ignored files stay out of the code map when git fails.** In a git project where git could not
  list the files (not installed, another user's repository, a damaged index), the map took in what git ignores: build
  output, local dumps, settings with secrets. Now `memo index ingest`, `memo index update` and `memo org directives`
  (given a directory) stop with an error that says why; `memo index … --no-gitignore` still takes them all in. A folder
  name holding a line break can no longer bring a line of a file outside the project into the map.

- **Added: a reminder to save, when a prompt settles something (`MEMO_SENSE_NUDGE`, off by default).** The agent
  is the one that judges what is worth keeping, but it forgets to write. With the setting on, the Claude Code
  prompt hook checks what you typed (pure Lua, no model), a short "yes" too: an approval of what the agent just
  proposed or asked, a rule, a stated fact or a reference, but not a question. When it fires, the agent gets one
  line it reads and you don't see: save the result with `memory_write`, not the question. On 165 real turns it fired
  on 72 % of those worth keeping and on 55 % of all prompts, about 22 tokens a prompt. The hook now runs `memo nudge`
  in the foreground on every prompt in a luamemo project, setting on or off: about 35 ms of memo's start-up a
  prompt (off, it prints nothing and records nothing). `memo nudge [--why]` runs the same check on JSON turns; `--why`
  says what it found. Each check is recorded in the database by a memo started detached, so the prompt does not wait
  (a new table, `lm_nudge_log`: when, the scope, the
  session, whether it fired and why, never the text; kept as long as the usage log, `MEMO_FEEDBACK_RETENTION_DAYS`),
  and `memo usage` reports how often the line was given, why, its token cost, and what the agent wrote after a
  prompt with it and after one without. The rule "save what was settled, not the question that led to it" is also
  in the agent's instructions (the MCP server, the skill and the agent).

- **Removed: sensing no longer stores a rule on its own (`MEMO_SENSE_CAPTURE`, `MEMO_SENSE_CAPTURE_SIMILARITY`).**
  `memo sense` and `memory_sense` used to store a short "always …" / "from now on …" turn as a `decision` memory
  when no memory held it. It worked by keywords, and it stored the words of the prompt rather than what was settled;
  the agent, reminded by the nudge above, writes a better memory. Sensing now only records corrections, rules and
  praise on the memories they concern; its answer no longer has `captured` / `captured_ids`, and the brief's
  "rules: … stored automatically" line is gone. Rules stored earlier stay as they are (tagged `auto-captured`; delete
  one you don't want with `memo delete` or `memory_delete`). A settings file that still sets either name gets a
  warning that says what replaced it.

- **Fixed: a full `memo serve` could close the wrong connection.** When an address, or the whole server, holds as many
  open connections as it may, a new one takes the place of the one silent longest. After a short stall the server
  chose before it had read what was waiting: a device that had just sent more of its request could be closed instead
  of a silent one, and when more requests were waiting than may be open, some were closed unanswered. It now reads
  what has arrived before each new connection. Found by the macOS CI job.

- **Fixed: feedback sensing reads only what a person typed.** Claude Code submits a subagent's hand-back and a
  background task's notification as a prompt, and the UserPromptSubmit hook passed them to `memo sense` as the
  user's words: a "No, …" or an "always …" in an agent's report counted as your correction or rule. In this
  repository's own memory 48 of the first 64 sensing events came from such text, and a status note reached the core
  tier on them. Sensing (the hook, `memo sense`, `memory_sense`) now skips a user turn that the harness put there (a
  hand-back, a task notification, a slash command's expansion) or that holds pasted text, and removes the blocks the
  harness adds beside your words (`<system-reminder>`, `<ide_opened_file>`, `<ide_selection>` …, even one left open)
  before reading the words beside them. The events already
  recorded stay until you remove them. The golden set of owner turns (development) uses the same rule, which now
  also leaves out hand-backs.

- **Added: automatic backups, checked.** Background maintenance (`memo maintain`) now backs each database up at most
  once a day (`MEMO_BACKUP_INTERVAL_HOURS`, 24; 0 turns it off), before it changes anything: the same copy as
  `memo backup`, written under a temporary name, opened again and checked with `PRAGMA integrity_check`, and only
  then named `<data dir>/backups/<name>-auto-<id>-<date-time>.db` (`<id>` from the database's full path, so two
  databases with one name never share a rotation) — one that fails is removed and the run reports it. The newest
  `MEMO_BACKUP_KEEP` (7) are kept. When a backup holds less than half the memories an earlier one holds, the newest
  backup that still holds at least half is kept besides — whatever the rotation, or a count that grows back, says —
  until you delete it: a database emptied by mistake and noticed a week later still has its last good backup. Emptied
  again after it grew back, the regrown database's newest backup is kept too (once a backup is kept, only backups
  taken after it are measured). The session brief, `memo doctor` and `memo maintain` run by hand name each one until
  then; a background run's log line names them when it takes a backup. Not with
  `MEMO_MAINTENANCE_BACKGROUND=false`: no background run, no automatic backup. A backup made with `memo backup` is
  never removed, and `memo backup` now checks its copy the same way. Backups keep what the database held, deleted
  memories (and encrypted secrets) included: about a week, or, for a kept one, until you delete it. Why: on
  2026-12-02 an agent's ad-hoc command destroyed a project's database, and its newest backup was 40 days old.
- **Added: an agent asks before a command names a luamemo database.** A PreToolUse hook (`hooks/claude/guard_live_db.sh`,
  matcher `Bash|Write|Edit|NotebookEdit`; the plugin wires it, and so does `memo agent install`) holds any command or
  file write that names luamemo's data directory or anything in it (`rm -rf <dir>`, `<dir>/*`, a database, a backup),
  in the usual spellings (`~`, `"$HOME"`, `${HOME}`, another home's, `$XDG_DATA_HOME` in any form), or a file named like a
  project's database (`<name>-<8 hex digits>.db`, `-wal`, `-shm`) anywhere, until you say yes, and says what to use
  instead. A path holding `/eval-data/<name>` (benchmark databases) is let through in a command of plain words
  (HOOKS.md says which). It stops an agent naming a live database by accident; it reads the command's text and is not
  a sandbox (HOOKS.md lists what it cannot see). An ordinary command is answered without starting `jq`. The destroyed database: `luajit -e '…' out.jsonl ~/.local/share/luamemo/<db> …` made
  it the script's first argument (`-e` does not leave `arg` unset), and the script truncated it.
- **Fixed: a damaged database says so.** Opening a file that is not a database, or a malformed one, now gives "the
  database file … is damaged or is not a database (…)", what to do in order (change nothing; copy it with its `-wal`
  and `-shm` while they are still there; then stop what uses it; then restore a backup: USAGE.md, "Restore a
  backup") and where the backups are, from `memo doctor` and the MCP tools alike. It used to give SQLite's words
  for whichever statement read it first — read-only, "FTS5 is not available in this SQLite", because the FTS5
  registration called any failure that.
- **Fixed (tests): a test file runs only through the test runner.** Run on its own, a test file read the checkout's
  `.luamemorc` — which outranks an environment `MEMO_DB` — and the real data directory, and wrote into the real
  database (on 2026-12-01 one wrote a test scope's rows there and set off its maintenance). Every test file now stops
  at once without the runner's mark (`eval/tests/_isolated.lua`), before it loads anything else;
  `eval/tests/test_runner.lua` checks every file does.

- **Added: the static embedder (`MEMO_EMBEDDER=static`), pure Lua, no service, no native code.** A Model2Vec model's
  word vectors: a text's vector is the mean of its tokens' rows (the first 512 tokens), L2-normalised — what Model2Vec
  computes, to a cosine of 1.0000000 on 2,000 public texts and 8,472 real memories. The model, `MEMO_STATIC_MODEL`:
  a model luamemo lists — **potion-base-8M-f16** (256 dimensions, 14.6 MB), **potion-base-8M-q8** (the same in 8
  bits, 7.5 MB) or **potion-base-8M** (Minish Lab, MIT, the same model in full precision, 29.5 MB) — or the path of a
  Model2Vec folder luamemo can read (one F32 or F16 table of rows, or an I8 one with a scale per row, and BERT's
  uncased WordPiece tokenizer; EMBEDDERS.md). **It has no default model:** `memo calibrate` picks potion-base-8M-q8
  when the machine reports less than 1 GiB of memory available and potion-base-8M-f16 otherwise (or when it can't
  tell), keeps a listed static model already installed that answers, and records the choice; unset, the static
  embedder refuses to start and names `memo calibrate`. `memo model install` with no name goes by the free memory
  only (q8 under 1 GiB, f16 otherwise): unlike calibrate, it does not look at what is installed or set.
  The f16 and q8 copies are luamemo's own, made reproducibly by `eval/release/static_copy.lua`. f16: the table in
  half precision (half the download; 17.5 MB of memory instead of 32 with every row read; vectors within 3·10⁻⁸ in
  cosine of the full model's, the same golden-set rankings). q8: each row as 8-bit whole numbers times one scale (a
  quarter of the download, 10 MB of memory; vectors within 8·10⁻⁵, the same golden-set scores). Both have the
  full model's same-memory threshold (0.95, measured for each) and the vocabulary in a compact form,
  `tokenizer.wordpiece`, which takes a fresh process from loading the model to its first vector in about 8 ms instead of 14
  (the JSON parse is most of the difference). An F16 table's values are widened through a table
  luamemo builds itself, and an I8 table's scales are checked as bits first: never a float read from the file as a
  float before its bits are known. `memo model install` downloads a listed model from a copy in luamemo's own GitHub releases, checks
  every file against the SHA-256 this install ships, and puts the folder in place by renaming it (never rewriting a
  file a running process has mapped; `--quiet`: only the download and its result); `memo model status` shows what is
  listed and installed, every checksum checked.
  `memo calibrate` picks static after a set-up GGUF model or a running embedding service and before hash, records
  `MEMO_STATIC_MODEL` by name, and — when hash would be the pick — offers to install it, with its size, and asks
  first. Against hash with its new 0.5 / 0.5 blend (below; 95 % paired intervals): golden set of 46 real searches MRR
  0.821 vs 0.784 (+0.036, −0.047 to +0.119), R@1 73.9 % vs 67.4 %; LongMemEval `_s` R@1 71.8 % vs 55.2 %; LoCoMo
  R@10 +1.9 points (0.0 to +3.8); ConvoMem R@1 −0.5 (−2.2 to +1.2); personalization R@1 +2.8 (−13.9 to +19.4) — so
  against the improved hash it narrowly misses the "LoCoMo or ConvoMem clearly better" line of luamemo's gate for a
  default embedder (it passed against the old blend: LoCoMo +2.0, +0.1 to +3.9); calibrate still prefers it to hash,
  as the better embedder this machine can run. On one
  core: ready in 16 ms, a short text 1 ms, 270 words
  3.4 ms, 3 MB of memory added after one text (32 MB with every row read). Its same-memory threshold, measured as hash's was: 0.95. The
  weights are read through a parser that checks every offset and size before using it, and the tokenizer matches
  Hugging Face's id for id on the same texts. `memo eval` and the benchmark runners take `--embedder static`.
- **Changed: with the hash embedder, search weighs meaning and words equally.** `MEMO_HYBRID_WEIGHTS` has no fixed
  default any more: unset, it is the blend measured for the embedder in use — `{"vector": 0.5, "fts": 0.5}` for hash,
  `{"vector": 0.7, "fts": 0.3}` (as before) for every other; a value you set still wins, key by key: a weight it
  leaves out comes from that default (with hash, `{"vector": 0.6}` keeps fts 0.5; before, a missing weight was 0.7 or
  0.3), and a search's own `hybrid_weights` overrides the setting the same way. Measured per question against
  the old 0.7 / 0.3 with hash: golden set of 46 real searches MRR +0.043 (95 % interval +0.004 to +0.094), LongMemEval
  `_s` R@1 +1.0 points (+0.2 to +2.0); LoCoMo +0.4 (not clear), ConvoMem and the personalization set identical on every
  question. For the static embedder 0.7 / 0.3 stays best. `memo tune-weights` marks the embedder's own blend as the one
  in force.
- **Added (development): luamemo's own engine, the first parts — llama.cpp's arithmetic in Lua and C (plan Phase
  6).** It is the ground the in-process models can move onto; the first is gemma-4-E2B, below. `luamemo.nn.gguf`
  reads a GGUF file (version 3) safely whatever it holds, on llama.cpp's own rules or stricter (it agrees with
  llama.cpp's reader on 27 real files). `luamemo.nn.bpe` is a GGUF's byte-level BPE tokenizer, id for id llama.cpp's
  (SmolLM2's pre-tokenizer; 3,459 test texts and 8,472 real memories, 0 differ), with `luamemo.nn.bpe_unicode`, the
  Unicode 15.1 table llama.cpp really uses; `wordpiece.from_gguf` reads a BERT GGUF's vocabulary back to Hugging
  Face's. `luamemo.nn.kernels` computes with `nnkern/nnkern.c` (installed by `memo nn install`, below;
  never loaded from a data directory that depends on the working directory, and refused unless it exports every
  function luamemo calls) or its pure-Lua twin `luamemo.nn.kernels_pure`, the two bit for bit the same: F32, F16, BF16, Q8_0, Q5_0, Q4_K and
  Q6_K weights, the norms, RoPE, softmax, SwiGLU and GELU. `luamemo.nn.llama` (the generation path, one token at a
  time) and `luamemo.nn.bert` (an embedding) run a model on them, its weights read in place from the mapped file
  (`luamemo.nn.tensor`). Both give llama.cpp b11829's x86-64 results bit for bit: SmolLM2-135M in five weight types
  and 360M, 2,947 and 1,443 steps, every logit equal; MiniLM's embeddings equal with flash attention off.
  `luamemo.chat` is now the one place that knows the chat formats (moved out of `sensing/generate.lua`, unchanged in
  what it writes) and where an answer ends (`chat.stops`, from the file's end tokens). Tests: models written at test
  time against a float64 reference; `eval/nn/kern_check.sh` checks the C kernels against ggml itself (a dev check);
  and `test_nn_fixture` runs tiny models against llama.cpp's own answers, pinned in `eval/fixtures/nn/` — CI has
  no llama.cpp.
- **Added (development): on x86-64 the engine is faster and lighter than llama.cpp with flash attention off, still bit
  for bit the same; on arm64 it rounds its own way, to be fast there too (plan Phase 7).** It computes on several
  threads (`kernels.threads`; any count gives the same bits) and a prompt in batches (`Model:prompt`) instead of token
  by token. It also reads Q5_K, Q3_K, Q2_K, IQ4_XS, IQ4_NL and Q4_0 weights, and can keep the K half of its cache in 8
  bits (`kv = "q8_0"`). The cache takes memory only for the positions a run writes, so a larger context limit costs
  nothing; the limit no longer changes the results either (one that was no multiple of 256 did, in the last bits).
  `nnkern/build.sh` builds for the instruction sets the CPU has and records them, and a library built for a CPU with
  more is refused instead of crashing; on arm64 it uses the dot product, half-precision arithmetic and the 8-bit
  matrix products where the CPU has them. Measured on an i5-11400F against llama.cpp b11829
  with flash attention off, each engine at its best thread count, SmolLM2 135M and 360M in five weight types: a long
  prompt 1.3–1.8 times as fast, generation 1.07–1.17 times, 0.5–0.8 of the memory; MiniLM's embeddings 1.9–2.2 (short texts)
  and 1.7–1.9 times (long texts), and at least as fast as llama.cpp with flash attention on (1.6 and 1.02–1.16 times).
  Where it is not ahead: a prompt of a few tokens on one thread can be 3 % slower, and generation at six threads, its
  best count, can use up to 1.4 times the CPU time of llama.cpp at four. On arm64 the x86-64 results cannot be had at
  llama.cpp's speed: their additions follow the wide registers of an x86-64 CPU, and llama.cpp's own ARM build gives
  other last digits too. So on an arm64 CPU with the dot product and half-precision arithmetic (Apple's, and Arm's from
  about 2018) the matrix products of 8-, 5- and 4-bit block weights (Q8_0, Q5_0, Q4_0, IQ4_NL) and a batch's attention
  now add in that CPU's own order. The results are as close to the exact ones as llama.cpp's ARM build is, on real
  models (perplexity 36.33 for 36.31, the same most likely next token at 97 % of the positions, embeddings at a cosine
  of 0.9998), and the same on any number of threads. `kernels.exact(true)` computes the x86-64 bits there as before.
  The other weight types (F32, F16, BF16, Q2_K to Q6_K, IQ4_XS) and the attention of a single generation step keep the
  exact code on arm64. Measured on GitHub's Linux (Neoverse) and Mac (virtual M1) runners against llama.cpp with flash
  attention off, each at its best thread count, SmolLM2 135M in Q8_0 and Q4_K_M, 360M in Q8_0, and MiniLM in Q8_0: a long
  prompt 1.3–3.2 times as fast, generation 1.04–1.3 times, embeddings 1.8–1.9 (short texts) and 1.4 times (long texts),
  0.3–0.56 of the memory. Where it is not ahead there: generation on one thread runs at 0.94 times llama.cpp's speed for
  the Q8_0 files on Linux, and with flash attention on llama.cpp generates up to 1.15 times as fast and embeds up to
  1.04 times as fast. Files in the other types are not timed on arm64. The engine's main loops are also written out for the
  registers of arm64 (NEON) and of x86-64 CPUs with AVX2 but no AVX-512, with the same bits as before; that made the
  AVX2 build 1.7 to 3.1 times as fast as before on a prompt of 125 tokens (four SmolLM2 files), up to 1.3 times in generation, and 1.6 to 2.1
  times on MiniLM (one thread, measured on the i5-11400F running that build). New dev checks:
  `eval/nn/speed_bench.lua` (speed, CPU and memory against llama.cpp, or before and after a change), `eval/nn/arch_check.sh` (the same bits on x86-64 and emulated arm64, and how far
  arm64's fast path is from them), `eval/nn/quality_check.lua` (that distance on real models) and
  `eval/nn/pool_check.sh` (the threads), with two CI jobs, `arch-check` and `speed-arm`.
- **Added (development): luamemo's own engine writes answers (plan Phase 8.1).** `luamemo.nn.generate` is its token
  loop: a prompt in, the text out, and why it ended (the model finished, the token limit, a full context, a time limit,
  or the caller, who sees every token as it comes). On three SmolLM2 files, a short and a 2,750-token prompt each, its
  answers of up to 200 tokens are byte for byte what llama.cpp writes on x86-64 with flash attention off. A model file
  whose tokenizer and weights hold different numbers of tokens, or with a token of more than 512 bytes of text, is
  refused with a reason. A time limit ends it within one token, or inside a long prompt
  within one layer's work: up to about 0.1 s late with SmolLM2 360M on one core.
- **Added (development): a model's answer as a JSON object that always parses (plan Phase 8.2).** `luamemo.fields`
  starts the model inside `{ "title": "`, lets it write its own words, finds where each text really ends (quotation
  marks a model forgot to escape, an object or code quoted in the text, or fields nobody asked for, do not break it)
  and writes the JSON itself. A model that writes on after its object is stopped. With luamemo's own engine, SmolLM2
  360M gave a valid object for 12 of 12 batches of real notes, where 1 of 12 could be read before. Valid is not useful:
  those notes keep 0.8 % of the facts, against 28 % when the same model writes plain text.
- **Added (development): Gemma 4's tokenizer in pure Lua (plan Phase 8.7).** `luamemo.nn.spbpe` cuts a text into the
  numbered pieces Gemma 4 reads, number for number as Hugging Face's `tokenizers` does with Google's own
  tokenizer.json: no difference over each of the 262,144 tokens' own texts, 60,000 random mixes of them, this
  repository's files and 8,487 real notes. llama.cpp gives the same but for two things: it reads seven of Gemma's
  special tokens in any text, and half a surrogate pair as a character. The vocabulary (11 MB) stays in the model's
  file and is read there: opening it takes about 10 ms and 1.6 MB of Lua's memory, where the same tables in Lua take
  55 MB. The byte-level tokenizer (`luamemo.nn.bpe`) shares its merging code, which made it about 12 % faster on its
  test texts, with the same answers.
- **Added (development): luamemo's own engine runs Gemma 4 E2B (plan Phase 8.7).** `luamemo.nn.gemma4` computes the
  language part of Google's "mobile" version of the model, whose weights have 2, 4 or 8 bits. Its layers work on whole
  numbers, with new kernels for them in C and in Lua (the same bits, on x86-64 and arm64). Along 5,087 places of real
  answers it picks the same next word as a reference that computes the model with 8-bit weights in 96.2 % of them; that
  reference, run with a cache of another precision, agrees with itself in 96.2 %, too. Fifteen batches of real notes, up
  to 3,380 tokens each, gave fifteen finished answers in valid JSON: the three full ones in 26 to 28 seconds on two
  threads of an i5-11400F, 35 to 37 with a build for CPUs without AVX-512. The peak was 907 MB, of which about 40 MB are
  the engine's own memory and the rest pages of the model's file. `eval/nn/gemma4_convert.lua` makes that file (1.9 GB)
  from Google's.
- **Added: luamemo's own engine can write the summaries (plan Phase 8.7).** `MEMO_GEN_MODEL` takes `gemma-4-E2B`, or the
  path of a folder that holds its file, as well as the path of a `.gguf`; what it names picks the engine, for every
  feature that asks a language model: the scheduled summaries, consolidate's merge, the digest's observations and
  `memo sense --generative`. No GGUF runtime is needed, but the engine's C kernels are: `memo nn install`, below.
  `memo doctor` says what is missing when the model can't run, for a `.gguf` too (it only pointed to `memo gguf status`,
  even when the file was not there). The model is asked for a note under 1,500 characters, the prompt is cut
  to fit by counting its tokens, and an answer that is not a finished title and body is an error, never a summary. On
  twelve batches of six real notes: twelve finished answers, 14.7 % of the concrete facts kept and 4.1 % invented, against 15.7 % and 3.7 % with gemma-4 E4B through llama.cpp,
  which takes 7.2 GB of memory; 73 more batches gave 73 finished answers. A batch of twenty notes takes 27 seconds on
  two threads of an i5-11400F and about 1 GB, which the MCP server gives back when its answer is done.
- **Added: `MEMO_GEN_BACKEND` says which engine runs a `.gguf` language model (plan Phase 9.1).** `llama` is the GGUF
  runtime (llama.cpp), and so is `auto`, the default: nothing changes until you set it. `nn` is luamemo's own engine, for
  every feature that asks the language model; for now it can run two families, SmolLM2 and Qwen3.5. A file it can't run
  is refused with what in the file is in the way (a weight the engine would have to leave out is one such thing), and the
  other engine is never used in its place. Models that luamemo lists, and folders, run on its own engine whatever the setting says. `memo doctor` has a new line, `engine:`. A mistyped
  `MEMO_GEN_BACKEND` or `MEMO_GEN_MARKUP` stops a `.gguf` language model, and the warning says so.
- **Changed (development): one decoder for the families of `.gguf` language models (plan Phase 20.1).**
  `luamemo.nn.llama` describes a family by what its files leave unsaid and reads the rest from the file, the heads' size
  too where it is no share of the embedding (checked bit for bit against llama.cpp). The engine's BERT encoder now
  refuses a file with a weight it does not compute, in any layer.
- **Added: Qwen3.5 `.gguf` files on luamemo's own engine (plan Phase 20.2).** With `MEMO_GEN_BACKEND=nn`, the text part of
  these models runs as in llama.cpp, bit for bit on x86-64 with its flash attention off: most of their layers carry a
  state from token to token in place of a cache of every token. A file with layers that predict further tokens
  (`nextn_predict_layers`; llama.cpp's `convert_hf_to_gguf.py --no-mtp` leaves them out) or the mixture-of-experts variant
  is refused by name. So is, at once and whatever its family, a file whose sizes ask for far more working memory than a
  model in a file that small needs. Measured on an i5-11400F with the 0.8B in
  Q4_K_M, at 1, 2 and 4 threads: a long prompt 1.24 to 1.32 times as fast as llama.cpp, generation 1.07 to 1.15 times, in
  540 to 620 MB of memory against 840 to 880. The 2B in Q4_K_M: a long prompt 1.11 to 1.17 times as fast, generation 1.02
  to 1.13 times, in 1,250 to 1,350 MB against 1,880 to 1,940; a prompt of 18 tokens takes it about 6 % longer at 2 threads.
- **Fixed: a prompt longer than the language model's context ended the whole process.** llama.cpp aborts the program
  that gives it one: the MCP server, or `memo maintain` in the middle of its work. It took a long turn, or twenty notes in
  Chinese or full of symbols, which hold more tokens than luamemo estimated. The GGUF runtime now counts a prompt's tokens
  first; summaries clip their notes until the answer has its room, and a prompt that still doesn't fit is refused with both
  numbers and the setting that raises the limit (`MEMO_GEN_NCTX`). The same abort is gone for the GGUF embedder with a
  context that is no multiple of 256. This needs the new runtime: `memo gguf install`, or `gguf/build.sh` again;
  `memo gguf status` says when the one in use is older, and `memo doctor` warns while the embedder or the language model
  runs on it.
- **Added: `memo nn install` gets the C kernels of luamemo's own engine, with no compiler and no checkout (plan Phase
  9.3).** Each release holds them ready-built for Linux on x86-64 and arm64 and for Macs with Apple silicon: under 1 MB,
  checked against the SHA-256 the package ships. The archive has a build for each generation of CPUs, and the fastest
  one this CPU can run is kept. Where a release has none for the machine, or they don't load there, the same command
  builds them from the package, which now holds their source: one C file, gcc or clang, about half a minute (`--build`:
  always). A download that is not the file expected is refused, and nothing is built in its place unasked. `memo nn`
  says what is installed and whether this machine can use it, and every message about missing kernels names the command.
  The Linux builds need glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9).
- **Changed: on a CPU with AVX-512 but without its VNNI instructions, `nnkern/build.sh` makes the AVX2 build.** An
  AVX-512 build without VNNI took three times as long as the AVX2 one to read a prompt with a model of 8-bit weights
  (1,444 ms against 474 for 300 tokens on SmolLM2-135M; both timed on an i5-11400F, which has VNNI and keeps its AVX-512
  build), 2.6 times with 4-bit ones. And a warning from a newer compiler than ours no longer stops the build.
- **Fixed: what `memo gguf install` and `memo eval install` leave on the machine.** When one of them was the first thing
  luamemo did there, its data directory could be read by the machine's other users; now it is private, as it always was
  when a database came first (one made before: `chmod 700 ~/.local/share/luamemo`). Files unpacked by root belong to
  root, no longer to the user number of the machine that packed the release. And a GGUF runtime is put in place, as a
  whole, only when it loads on this machine: nothing stays of one that doesn't, and one that is in use is never written
  over.
- **Changed: a write no longer looks for the language model each time.** With `MEMO_GEN_MODEL` set, every saved memory
  first asked whether that model could run, for the daily summary, and only then whether one was due. Now it is the other
  way round: a write takes 0.4 ms instead of 1.3 (hash embedder, an i5-11400F).
- **Changed (development): `eval/summarizer_bench.lua` no longer counts another spelling as an invention.** "2026" of
  2026-11-02, or "v0.3.0" for 0.3.0, is now reported apart, as respelled; `--score NAME…` measures saved runs again.
- **Added: `memo model install` goes on with a download that was cut short, and lists a language model.** What has
  arrived is kept when a download breaks off or is interrupted: the install tries again for as long as more arrives,
  and running it again later goes on where it stopped. Every file's SHA-256 is still checked before anything is put in
  place. It checks the free disk space first, shows a progress bar at a terminal, refuses a second install at the same
  time, downloads only the damaged files of an installed model, and `memo model status` says how much of an unfinished
  one has arrived. The list now holds gemma-4-E2B, the file above (1.9 GB, Apache License 2.0; its licence is installed
  with it): `memo model install gemma-4-E2B`.
- **Changed: the downloads of the GGUF runtime, the eval kit and its datasets no longer wait for ever on a server that
  stops sending.** They use the same downloader: a transfer that stands still for a minute is broken off and gone on
  with, given up after three tries without anything more, and the message says why (`HTTP 404`, `curl: exit 6`).
- **Fixed: `memo backup` shows a large copy's size in GB** ("2.0 GB", not "2048.0 MB").
- **Added (development): a small classifier on frozen vectors, `luamemo.nn.head`.** Multinomial logistic regression
  trained in pure Lua (soft targets, a temperature fitted on held-out data, nothing allocated per training step); its
  saved weights carry the embedding space they were trained in and are refused in any other. Nothing in luamemo uses it
  yet: `eval/nn/sentiment_head.lua` trains and measures a sentiment head with it on public rated data (GoEmotions,
  Apache-2.0; DynaSent, CC BY 4.0) for the signal strength planned for feedback sensing (eval/README.md).
- **Added: `THIRD_PARTY_NOTICES.md`.** What luamemo ships from others' work — the Unicode table behind its BERT
  tokenizer (Unicode License v3, via Hugging Face tokenizers, Apache-2.0) — with the licences' texts, and what it
  downloads on request (the listed models, each installed with its own notice; the GGUF
  runtime, llama.cpp, MIT, whose bundle now carries its licence; the benchmark datasets). The test suite's WordPiece
  fixture is luamemo's own: a vocabulary made from its test texts, which takes every tokenizer path at least as often
  as BERT's vocabulary did, checked against Hugging Face's tokenizer running the model's configuration with it. The README's security note now says how model files are checked, and that a
  checked download follows HTTPS-only redirects (GitHub's release assets redirect); luamemo's own HTTP calls still
  follow none.
- **Changed: `memo doctor` checks the embedder as a line of its report.** It used to stop with "luamemo can't
  start" when the embedder didn't answer; now it prints the whole report and a `[FAIL] the embedder doesn't answer: …`
  line (exit 1) — a missing model names `memo model install`, a wrong `MEMO_EMBED_DIM` names the value to set. That
  message is also what a search or write now says: "the embedder gives 256, MEMO_EMBED_DIM is 384 — memo config set
  MEMO_EMBED_DIM 256" (it said "dimension mismatch: got 256, expected 384"), and luamemo's start no longer tells an
  in-process embedder to check its URL.

- **Changed: importance breaks near-ties instead of deciding the order, and a relevant core memory comes first.**
  Search multiplied a memory's score by `√importance` (`MEMO_IMPORTANCE_CURVE=sqrt`). With a dense embedder, whose
  similarities lie close together, that let a scope's most important memories come first for unrelated questions:
  on a golden set of 50 real searches with EmbeddingGemma 2, MRR 0.612. The new default `MEMO_IMPORTANCE_CURVE=bonus`
  multiplies by `1 + β·log(1+importance)/log 11` with β = `MEMO_IMPORTANCE_BONUS` (0.10), so importance lifts a
  score by at most 10 %: MRR 0.802 (+0.191, 95 % interval +0.094 to +0.295); with hash 0.718 → 0.741. On the
  100,000-entry corpus R@1 rose from 65.6 % to 74.1 % (commit questions 1.1 % → 56.8 %, "who requires X" 31.9 % →
  77.4 %; across 8 scopes 62.4 % → 72.4 %). LoCoMo, ConvoMem and LongMemEval rank every question as before (every
  memory there has importance 1). Tier never counted in ranking, so an org directive (written with importance 1.0)
  lost to any note with more importance, although FEDERATION.md and `memory_search` promised directives first: now
  a core memory (tier 3: an org directive, a mistake the digest escalated, a memory written with importance 9 or
  more) among the three most relevant candidates (at any limit) moves to the front when it stands clearly above the unrelated ones —
  0.2 of the way from the floor to the best relevance, the floor being the median relevance of the vector and text
  candidates (0 with fewer than 10 of them); an off-topic one does not, and a reranker, when on, may still reorder.
  `sqrt`, `log` and `linear` stay selectable and give the old order exactly. `golden_run.lua rank` takes `--set
  MEMO_NAME=VALUE` for a search setting (a ranking run configures luamemo itself, so a setting in the environment
  never reached it), checked as `memo config set` checks it — the two now share `settings.check_assignment` — and
  recorded masked; it copies each memory's tier. Tests: `test_importance_curve` (J1–J4 of plan Phase 15, with a time
  phrase and with real importances across scopes; the rule's fixed numbers at their boundaries), `test_multiscope`
  with the importances real writes give, `test_golden_run` (`--set` refusals, in force during the run, the tier copy).

- **Changed: the README is a short landing page; the detail moved to its own documents.** The README keeps what
  luamemo is, the quick start, install, connecting a client, a guide to the documents, a benchmark summary and how
  it works. The rest moved, unchanged in substance: `USAGE.md` (where data lives, how memory stays tidy, every
  `memo` command, settings, the codebase map), `HOOKS.md` (Claude Code hooks, `memo agent install`, the VS Code
  plugin), `LEARNING.md`, `SECRETS.md`, `FEDERATION.md`; the MCP tools and each client's setup were already in
  `mcp/README.md`, and how a search ranks is now in `RETRIEVAL_TUNING.md`. Stale parts were removed: the comparisons
  with the PostgreSQL store (their history is in `eval/README.md`), a latency table from 0.5.0, ConvoMem's numbers
  from before this release's re-measurement, a hand-wired hook recipe (`memo agent install --with-transcripts`
  wires those hooks), and the *Upgrading from 0.4* section, whose `psql` → `memo import` recipe is now in the 0.5.0
  entry below. `memo help`, `memo agent --help` and calibrate's client hint point to the new documents.
- **Fixed: a question about a period that is still running ranks the newest memories first.** Any period that
  includes now ("today", "this week / month / year", "past week", "recently", "the last N days / weeks / months /
  years", "in 2026" or a bare "2026" during 2026) used to favour the memories nearest the middle of the period, so from
  the 16th of a month "this month" put a memory from the 15th above one from today (and "this week" preferred three
  days ago). Such a period now ends at now, a memory dated after now is outside it, and the newest rank first (read
  straight from the `(scope, created_at)` index, one scope at a time when a search names several, without sorting the
  window); a period that is over ("last month", "in June", "yesterday", "last week") still favours its middle. The
  same flaw made `recall_bench.lua --mode ci` pass only from the 1st to the 15th of
  a month; its baseline (MRR 0.747822) now holds on every date, and the test suite runs it (`test_recall_bench`), so a
  drift fails CI instead of waiting for a manual audit.
  With the hash embedder, LoCoMo and LongMemEval (oracle and `_s`) rank every question exactly as before (their
  memories are dated long ago, so no running period covers them). ConvoMem has no dates, so its sessions are all
  written "now" and a running period ranks them by the order they were written: 22 of its 2,478 questions moved one
  place (12 down, whose answer is in the first session; 10 up, in a later one), R@1 83.01 → 82.89 %, MRR 0.8923 →
  0.8917. ConvoMem's entries in `eval/baselines.json` and eval/README's table were re-measured with all four embedders
  (`memo eval run convomem`): R@1 moved by 0.1–0.2 points; R@5, R@10 and the miss rate did not move.
- **Fixed: a memory written as a second turns is no longer missing from "today".** The period of such a question ended
  at the system's coarse clock, which turns to the next second some milliseconds after the clock that dates the
  memories (up to 5 ms measured): for those milliseconds the newest memories counted as written after now, and "today" or
  "this month" ranked them without their date. Both now go by one clock. It showed as a rare failure of `test_recall_bench`.
- **Fixed: `memo config unset` says what it did and what applies afterwards.** For a key the file did not hold it
  printed only "MEMO_X is not set in .luamemorc", which read like a result of the command; after a removal it could
  name the wrong value ("the default applies") when the environment, or the other file under an older name, set it.
  Both now end with the value in force and where it comes from: the default, the environment, or the other settings
  file with the command that removes it there (`MEMO_X removed from .luamemorc. In force: log, from ~/.luamemorc
  (memo config unset MEMO_X --user removes it there).`). `memo` keeps the value a settings file hid from the
  environment it was started with (internal `MEMO__ENV_*`, `MEMO__RC_KEYS`), so that answer is right. `unset` reads
  the file as written: a project file memo did not write is left alone with how to trust it (it used to say the key
  "is not set" in a file that held it), a name a project's file may not set is removed from it, and so is an
  `export KEY=` line. Tests: each of these, and the whole path a person takes — `memo config set MEMO_IMPORTANCE_CURVE log` changes
  both `memo search` and a newly started MCP server's `memory_search`, and `unset` gives the default back.
- **Fixed (security): a settings file can no longer set memo's internal `MEMO__` variables.** A project's
  `.luamemorc`, once trusted, could set `MEMO__BIN`, the program memo starts for background maintenance after a write,
  and memo ran it: a project's settings named code to run, which they never may (`MEMO_LUA`, the native libraries and
  the GGUF shim are refused there for that reason). `memo`'s loader and `settings.read_file` (the MCP server's) now
  skip every `MEMO__` line, with a warning from `memo` naming it. Tests: a trusted project file's `MEMO__BIN` is never
  run by writes that start maintenance, and a `MEMO__ENV_…` line cannot change what `memo config unset` reports.
- **Added (development): summaries a person can read, and a probe for any embedder.** `eval/summarizer_bench.lua --read NAME`
  writes every batch's sources beside each summary, with a line to mark it, to `eval-data/summaries/NAME.md`
  (outside the repository, 0600): no metric sees a reversed meaning — the default model, gemma-4 E4B, flipped a
  statement in 2 of 12 batches of real notes ("never hits 1.0" became "caps at 1.0"), keeping every fact the fold
  review counts. It also reports facts kept per 100 characters (plain "keeps" rewards a longer summary).
  `eval/clustering_probe.lua --embedder hash` measures the same-memory threshold on the same notes with another
  embedder.
- **Added (development): `eval/nn_bench.lua`, a timing harness that cannot lie quietly.** It runs named variants in alternating
  order for at least 5 rounds, reports the median and the min–max with the paired ratio against a baseline, and fails
  the run when a child crashes, times out, prints nothing or prints no number. It refuses to start on a loaded machine
  (`--force` labels the numbers contended) and records the CPU, kernel, LuaJIT, compiler and git commit. An `--out`
  through a link that cannot be followed (a loop, a missing directory) is refused before any round, the same on Linux
  and macOS: the new `util.canonical` / `util.readlink` walk the path in Lua with readlink(2), counting every link of
  the lookup against the kernel's own limit, because BSD `readlink -f` differs from GNU's (loops, missing directories,
  new names, `--`). Tests: `eval/tests/test_nn_bench.lua`, `test_pure` (links, loops, the kernel's link limit through
  a real and a linked directory); usage: `eval/README.md`.
- **Fixed: `memo config set` keeps a linked `~/.luamemorc` (or `~/.memorc`) on every macOS.** A settings file a
  dotfiles manager links is written where the link points; the link was followed with `readlink -f`, which macOS before
  12.3 does not have, so there the link was replaced by a plain file (and the dotfiles copy went stale). It is now
  followed in Lua (`util.canonical`), the same everywhere.
- **Fixed: a language model is prompted in its own chat format.** luamemo knew Gemma 4's and Gemma 1–3's turn
  markers only, and wrote Gemma 1–3's for any other model, so a ChatML model in `MEMO_GEN_MODEL` (SmolLM2, Qwen …)
  got markers it was never trained on and answered nonsense: SmolLM2-135M's summaries never parsed. The format is
  now read from the model's chat template — `gemma4`, `gemma` or `chatml` — for the summarizer, consolidate's merge,
  the digest's wording and `memo sense --generative` alike, and a model whose template is in another format, or has
  none, gets no prompt and an error naming the new setting `MEMO_GEN_MARKUP`, which picks the format by hand. A
  ChatML prompt starts with the system turn the model's template writes when given none (SmolLM2's, Qwen 2.5's): the
  model only ever saw prompts that begin with it, and without it SmolLM2-360M summarized the instructions instead of
  the notes (on six batches of real notes, asked for plain text: 6 % of their facts kept without it, 33 % with it,
  at about the same length). A marker inside a memory (`<|im_end|>` too) is defanged as before. `memo doctor` prints the format and where it came
  from, read without loading the model's weights (a new runtime function, `lmgen_template_of`; with an older runtime
  it says "not checked"), and fails when there is none luamemo can write; a runtime built before luamemo 0.5.2 can't
  read a template at all and keeps getting Gemma 1–3's markers, which `memo doctor` now warns about.
  `eval/summarizer_bench.lua` writes prompts the same way and reports the format (it hardcoded Gemma's markers, which
  once made a ChatML model look broken). Tests: `eval/tests/test_chat_format.lua`, with the stand-in runtime
  (`eval/fixtures/stub_gguf_shim.c`) now also a language model that answers with the prompt it got.
- **Changed: Granite's chat format, and thinking off for a thinking model.** Granite models (`<|start_of_role|>` turns)
  were refused as a format luamemo could not write; they are now prompted as their template prompts them, with the
  default system turn it always writes (Granite 4.0's "You are a helpful assistant. …"; none when the template builds
  it from today's date, as Granite 3's does). A template that opens a plain answer with an empty `<think>` block —
  Qwen3.5's by default, Qwen3's when thinking is turned off — gets that block after the model's turn opens: without
  it Qwen3.5-0.8B wrote the block itself before its answer, and answered differently. `MEMO_GEN_MARKUP` takes
  `granite`; `memo doctor` says "thinking off" when the block is sent. Found by running the small-model candidates
  through luamemo's own prompt path.
- **Added (development): the summarizer bench measures what a default model needs.** For the in-process model (each with
  `--backend gguf`): `eval/summarizer_bench.lua --threads N` (its CPU threads), `--prompt plain` (no JSON asked; the
  answer's first line is the title), `--full` (a full batch exactly as scheduled maintenance builds one: 20 memories,
  4096 context, 600 answer tokens — the request now comes from `summarizers/gguf.request`, the one `summarize`
  sends); its peak memory is reported too. With one backend, `--read NAME` also writes `NAME.json`, its summaries and
  each whole answer (two runs compared by their text; why a batch did not parse); and `--blind OUT NAME…` puts
  several such runs' summaries of the same batches into one reading file, shuffled under letters with no model named
  and no reason a summary is missing, and their key into a file of its own. Tests: `eval/tests/test_summarizer_bench.lua`.
  `extract.build_prompt`, used by tests only, is gone (`extract.run` sends `generate.prompt`'s prompt).
- **Fixed (tests): the suite no longer hangs when it is started with an open stdin.** `eval/tests/run.lua` passed its
  own stdin to every test file, and `test_cli` and `test_session_brief` run the session-start hook, which reads its
  stdin to the end as Claude Code's hooks do: started from a tool or a CI step that keeps a pipe open there, both
  files waited until their timeout. Each file now gets `/dev/null` (checked by `eval/tests/test_runner.lua`), and
  every hook call in the tests closes stdin itself, as Claude Code does after the hook's JSON.
- **Changed: "the same memory" is measured per embedder; with `hash` it is 0.90.** One threshold decides a duplicate
  write, a miss, a group to merge and an observation to reinforce, and its 0.95 had been measured with EmbeddingGemma 2
  only. Measured on the same 441 real notes with `hash` (`eval/clustering_probe.lua --embedder hash`), 0.95 found only
  51 % of the snapshots the session hooks save as a conversation grows — half of them piled up as separate
  memories — while 0.90 finds 98 % with 0.7 % of distinct memories wrongly matched (the rule: at most 1 % wrong, at
  least 95 % found). On short notes (under 300 characters) 0.90 wrongly matches no more than 0.95 does (1.2 % at
  both) and finds 88–94 % of their copies, against 18–29 %. Two short notes that differ in one word ("turn 1 …",
  "turn 2 …") are now one memory with hash. `MEMO_DEDUP_THRESHOLD`, when set, still decides; unset, it is the value measured for the
  embedder in use (hash 0.90, EmbeddingGemma 2 0.95), else 0.95, and `memo doctor` says where the number came from
  and warns for an embedder nobody measured.
- **Changed: `memo usage` says what its "confirmed useful" ranks mean.** They are the ranks of memories that were
  found and then confirmed, in the search that offered them: how high a found memory stood, not how often search
  finds the right one, and no way to compare embedders or settings — a golden set of real searches is
  (`eval/golden_run.lua`).
- **Changed: background maintenance yields to the agent, and its time box stops a model mid-answer.** The `memo
  maintain` a write starts runs at a lower priority (`nice -n 10`; nothing lowered it before) and its in-process
  models compute with `MEMO_MAINTAIN_THREADS` threads (2); the foreground's take `MEMO_GGUF_THREADS` (unset:
  llama.cpp's own choice, as before). `--max-seconds` used to be checked only between parts, so one summary on a CPU
  could run minutes past it; the time box now stops the language model inside its answer too — in the prompt's own
  computation as well as between tokens (gemma-4 E4B stopped within 0.02 s of it; the answer would have taken 68 s)
  — and an answer cut short is never stored: the batch stays as it was, an observation keeps its best member's text,
  and the daily summary slot is not given back (a batch too slow for the box is not retried at every write).
  llama.cpp's log is quiet: only its errors reach stderr, where every model load used to print about 1,500 lines
  (an MCP server sent them to its client's log); the embedder calls `llama_encode` itself for a model without a KV
  cache (EmbeddingGemma), which llama.cpp used to log as "cannot decode batches … calling encode() instead" — the
  vectors are the same. These need the GGUF runtime of this release (new functions `lmrt_quiet`,
  `lmgen_complete2`, `lmgen_set_threads`, `lmembed_set_threads`; `memo gguf install`, or rebuild with
  `gguf/build.sh`); an older one works as before. Tests: `eval/tests/test_gguf_controls.lua`, with the stand-in
  runtime recording what it was set to and answering slowly on demand.
- **Fixed: with Debian's or Ubuntu's LuaJIT, background maintenance runs in a session of its own.** That LuaJIT is
  built with Lua 5.2 compatibility, where `os.execute` answers `true`, not `0`, and luamemo's check for `setsid` read
  every answer as "not there": the `memo maintain` a write starts stayed in the writer's session, where a terminal
  that closes or a client that ends a hook's process group could stop it half-way. luamemo no longer asks Lua whether
  `setsid` and `nice` exist: the shell that starts the run checks for them (`command -v`, a builtin), so the answer
  does not depend on the interpreter. Every other check of a command's success goes through one function
  (`util.exec_ok`).
- **Fixed: a summary that says the opposite can no longer get its original deleted.** A folded memory was deleted at
  its review when it was never shown useful, or when the summary kept enough of its concrete tokens (numbers, names,
  files) — and a summary can keep them all and flip the claim: today's default model, gemma-4 E4B, did in 2 of 12
  batches of real notes ("the sigmoid never hits 1.0" became "caps at 1.0"). Now the review sees the commonest
  reversal, a dropped negation — a token the original states within four words of a "not", "never", "isn't" … and
  the summary only without one — and corrects the summary with the original's sentence, useful or not (a false
  alarm costs a sentence: 1 of 40 real notes folded by gemma-4, where the whole sentence's negations gave 9);
  and a decision, or a memory of importance 3 or more, is never deleted on a language model's summary alone: it is
  held — archived, hidden from search, and held again at each review until its summary is marked wrong or is gone
  (no command releases a hold yet; the noop summarizer's joined text, which keeps every word, deletes as before). The check will miss a reversal with no concrete token in it; it is a guard, not a
  reader. `memo maintain` reports the held ones.
- **Fixed: a model that answers with the prompt's own placeholder no longer writes a summary.** The summary prompt
  ends with its format, `{ "title": "...", "body": "..." }`, and a small model often answers with exactly that
  (SmolLM2-360M on 3 of 12 batches). Every adapter (in-process, Ollama, OpenAI) took it as a summary: the memories
  it replaced were archived, and the fold review, finding none of their facts in `...`, would delete the ones never
  shown useful 30 days later. A summary now needs a title and a body with words in them (not only dots or "…"),
  checked in one place (`summarizers/_common.summary_of`), so the batch stays as it was. `eval/summarizer_bench.lua`
  counted the echo as "parsed" too; it now scores what luamemo would accept.
- **Added (development): a golden set of real searches, with pooled candidates and paired statistics** (`eval/golden.lua`,
  `eval/golden_label.lua`, `eval/golden_run.lua`). It samples the searches an agent really made, pools the top results
  of several embedders (shuffled, no names, no ranks) for a person to judge, and reports each system against a baseline
  with a paired bootstrap interval, plus the gate lines of the plan. The real text stays in the user's data directory,
  never in the repository. Tests: `test_golden_lib`, `test_golden_run`, `test_golden_label`.
- **Added (development): a golden set of the owner's own turns** (`eval/golden_turns.lua`): it samples typed turns from the Claude
  Code transcripts (never tool results, hooks or pasted text), scrubs them, spreads them over strata, asks the owner
  one question per turn (should luamemo keep this?), and reports today's patterns against those labels with Wilson intervals and the
  G-CLS numbers. Test: `test_golden_turns`.
- **Added (development): proposals for both golden sets** (`propose` and `review` in `golden_label.lua` and `golden_turns.lua`): answers
  prepared on the same blind screen are imported, checked, and shown to the owner, who accepts each with Enter (or by
  typing the same answer) or overrides it with a different one. Every label records how it was made (owner,
  accepted, overridden), and the reports count each. A second, independent set can be imported (`propose --second`;
  a set that copies most of the first word for word is refused); `agree` labels what both sets answer the same way, on the item as it is
  now, with source `agreed` (nobody reviewed it, both proposals kept), so the owner reviews only what the two sets did
  not settle, with both shown. `status`, the turns report and `golden_run.lua report` count agreed labels apart.
- **Changed (development): the eval runners share one set of small helpers, `eval/lib.lua`** (the seeded generator and shuffle, the
  JSON Lines reader, the median, text made safe for a terminal, every runner's setup — `--embedder`, EMBED_PROMPTS,
  the summarizer, `--weights`; a refused `--embedder` stops the run, where `clustering_probe.lua` used to fall back to
  the corpus' own — and the embedder SPEC grammar `golden_run.lua` and `nn/sentiment_head.lua` share), now part of the
  `memo eval` kit. Seeded results are
  unchanged for all non-zero seeds modulo `2^31 - 1` (`eval/golden.lua` with `seed = 0` now maps to state `1` like
  the corpus runners instead of `2^31 - 2`; `test_eval_lib` checks the shared sequences against the old copies). Two visible differences: a corrupt line in a JSON Lines
  file (the personalization set, a golden set) is now an error naming the line instead of being skipped, and
  `summarizer_bench.lua` reports a true median of the batch times (for an even count, the mean of the two middle
  values; it took the upper one before).

## [0.5.4] — unreleased

A bug-fix release for the GGUF embedder (`MEMO_EMBEDDER=gguf_ffi`) when luamemo is installed with LuaRocks.

- **Fixed: with luamemo installed through LuaRocks, the MCP server could not find a GGUF runtime built from source.**
  Every tool that embeds text (`memory_write`, `memory_search`, …) failed with "cannot open shared object file", while
  `memo` and `memo gguf status` said the runtime loaded. The rock installed a second copy of three modules beside
  `mcp/`; the server put that directory first on its module path, loaded the copy, and looked for the runtime next to
  it, while `build.sh` had put it next to the real modules. The rock now installs each module once, and the server runs
  its own install's modules however it is started (through `memo`, or directly). The runtime is looked for in one place
  that `memo` and the server share.
- **Changed: `build.sh` is `gguf/build.sh`, and it builds into `~/.local/share/luamemo/native/`** for a checkout, the
  plugin and a LuaRocks install alike, with no root needed (`gguf/build.sh --where` prints the place). `memo gguf status`
  shows which rule found the runtime and where `build.sh` is; `memo doctor` fails, and says what to do, when the
  embedder is `gguf_ffi` and the runtime is missing. `build.sh` now also accepts macOS's `libllama.dylib`. When
  `MEMO_GGUF_SHIM` names a file that isn't there, the message says it wins over a runtime built from source (building
  can't fix that) and offers `memo gguf install` or unsetting it. luamemo never loads a runtime from its default
  place when that place depends on the working directory (`HOME` unset, a relative `XDG_DATA_HOME`), and `memo gguf
  status` and `memo gguf install` don't touch it either: `status` says to fix `HOME` / `XDG_DATA_HOME` or to set
  `MEMO_GGUF_SHIM` to an absolute path, and `install` (which always installs into the data directory) says to fix
  `HOME` / `XDG_DATA_HOME`.
- **Action needed if you built the runtime from source** (not if you used `memo gguf install`): build it once more with
  `gguf/build.sh` (`memo gguf status` prints its path), or run `memo gguf install`. luamemo no longer looks for a runtime
  next to its modules; the embedder's error, `memo gguf status` and `memo doctor` name the old file and the fix.
- **Release checks.** The installed rock is now tested with the GGUF embedder, through `memo` and through the MCP server,
  with a stand-in runtime; a log of where each module was loaded from proves the server runs the installed ones; the
  GGUF runtime is built from source on Ubuntu and macOS in CI; and the prebuilt runtime a release is about to publish
  must load through the installed rock first (in a job with a read-only token, because it executes a library built
  from an upstream tag).

## [0.5.3] — 2026-11-10

A bug-fix release for the learned reranker (`MEMO_RERANK_ADAPTER=learned`). With any other reranker, nothing changes
except the usage log's retention and, for a dev sharing queries with an organization, the time pushed with each event
(both below).

- **Fixed: the learned reranker was trained on a signal search never gave it.** Training told the model how often each
  memory had been confirmed useful; search did not, so the model's largest weight did nothing in use and the other
  weights were whatever was left over. On a test corpus that put an off-topic memory first. Search now supplies the
  signal: one indexed query per search, and only where a promoted model exists.
- **Fixed: a confirmation trained on searches that had nothing to do with it.** It was paired with the five newest
  searches that had offered the memory, at any time; on a real log, 90 % of those came after the confirmation. It now
  labels only the newest search that offered the memory at or before it, within 10 minutes, on the same device. A
  `reversal` no longer counts as a positive, and a query with a time in it is left out (its results depend on when it ran).
- **Fixed: the gate approved models it could not judge.** The held-out examples could see their own labels, the split
  changed between runs, and every example was a case where a confirmed memory should win, so harm to other queries was
  invisible. Now the split is by query and reproducible, an example's confirmation count is as of when its search ran,
  training sees the pool `memory_search` sees (no tier-0 rows), and a model must find at least as many memories first by
  their own titles as the current ranking. A scope with too few memories to check that (fewer than 5 on the gate side) is
  skipped, not promoted.
- **Changed: models promoted before this release are not served.** The broken gate judged them, and serving the signal
  would change what they do. Search keeps its plain order until a new model passes. `memo learn --status` shows
  `"served": false`, and the rows are kept. Training is automatic where it was on; expect fewer promotions than before.
- **Removed: `MEMO_RERANK_WEIGHTS`.** The global weights file could only hold models no gate had judged, and nothing in
  luamemo wrote one. `memo config check` says so if it is still set.
- **Federation.** A dev sharing queries (`MEMO_ORG_SHARE=triples`) now says when each event and search happened (`at`, an
  added field: no protocol change), because the central pairs them by time; `signals` sends no time. Rows from a dev that
  has not upgraded are stored with their arrival time, so they pair only as the pushes happened to arrive. An
  organization's model trains without the confirmation counts, because a dev has only its own. A dev does not serve a
  model the central promoted before it upgraded.
- **Usage log retention.** Past `MEMO_FEEDBACK_RETENTION_DAYS` a search now stays only if a reinforcement labels it (it
  was the newest 20 per reinforced memory), so the first prune after upgrading can remove more rows than usual.

## [0.5.2] — unreleased

- Fixed: the Python parser crashed ("unfinished capture") on a `'''`-quoted docstring, which stopped any
  index run over a tree that contained one; the corpus build also skips (and logs) a source whose ingest fails.

### `memo usage` — how memory is really used

- **`memo usage [--scope S] [--days N] [--gap SECONDS] [--json]`** reads the usage log
  (`MEMO_FEEDBACK_ENABLED`, off by default) and reports signals that need no known right answer:
  searches a day, follow-ups within `--gap` seconds of the search before (asked again as it was, or in other
  words), what was said afterwards (praise, corrections, misses), and the rank at which a memory confirmed
  useful stood in the latest search that offered it. It only reads.
- **A search that finds nothing is now logged** (with `MEMO_FEEDBACK_ENABLED`; `feedback.log_no_result`):
  the clearest sign of a gap in memory. It is a log, never a memory: no `lm_memories` row, nothing a search,
  the brief or an export returns; it has no candidates, so the learners' training set and the org push (both
  go through the candidates) never see it, and sensing does not take it for an active log; kept `MEMO_FEEDBACK_RETENTION_DAYS` (below).
- **Fixed: `miss` events were recorded for writes nobody chose to make.** With the usage log on, a write that
  nearly repeats an existing memory is a "miss" (retrieval failed to bring it, so it was written again). It
  was also recorded for `memo calibrate` writing its scan rows again (one miss per row on every rerun: 12
  after four runs of a four-row project), for the session hooks' raw conversation (each tier-0 snapshot repeats
  the one before: 3 for 4 snapshots), a promoted summary, org knowledge and the benchmark ledger. Those
  writes no longer count (tier 0, and an internal `no_miss` flag that no tool can pass); an agent's or a
  person's own repeated write still does. The misses fed `memo usage`, the learners and what a dev pushes to
  an org, where each is applied as a bump to the memory's importance.
- **Fixed: a correction about a memory that was never retrieved stayed a "mistake" with the usage log on.**
  Sensing's own lookup of the memory a correction refers to was logged as a retrieval of it, so the memory was
  always a "candidate" and the mistake → miss reclassification could not happen (it worked only in tests, with
  the log off). That lookup is no longer logged.

### One source of truth for what features share

- **"The same memory" has one definition: `MEMO_DEDUP_THRESHOLD`.** A duplicate write, a miss
  (`MEMO_MISS_THRESHOLD`), `memo consolidate`'s merge and the digest's grouping (`MEMO_CONSOLIDATE_THRESHOLD`) and an
  observation's reinforce (`MEMO_CONSOLIDATE_REINFORCE_THRESHOLD`) now take it unless their own setting is set
  (`settings.same_memory`), so changing the one changes them all. They were four numbers (0.95, 0.90, 0.85 hard-coded, 0.80,
  0.75) that disagreed; measured with EmbeddingGemma 2 on a project's own memories (eval/clustering_probe.lua), 0.75 matched 99.5 %
  of unrelated memories, 0.90 flagged 13.4 % of genuinely new writes as a missed search, and only from 0.95 are a distinct
  memory (0.7 % wrongly matched) and its near-duplicate or snapshot (100 % found) told apart. The effective values are now 0.95.
- **One language model: `MEMO_GEN_MODEL`** (`luamemo.llm`). The summarizer gets an in-process adapter, `gguf`, that answers with
  that model (no server to run), and the new value `auto` uses it when one is configured and loads, else `noop`. Consolidate's
  merge and the digest's synthesis go through the same adapter; `ollama` / `openai` (with their URL and model) win only when named.
  Measured on twelve batches of real notes (eval/summarizer_bench.lua): in-process gemma-4 78 s a batch on a CPU, 3.9 % of its
  tokens invented, 16.5 % of the concrete tokens kept; Ollama gemma4:e4b on a GPU 17 s, 9.4 % invented, 24 % kept — it was chosen as
  the default for needing no server or GPU memory and inventing less. `memo doctor` shows the model and what follows from it.
  The summarizer's default was `noop` until the folding it does was archived and reviewed rather than deleted; it
  is `auto` now (below).

### The usage log, kept and read well

- **A search is kept `MEMO_FEEDBACK_RETENTION_DAYS` (90; 0: forever).** The usage log used to grow without limit.
  Now any search goes at that age, except the newest 20 (per scope) that offered each memory with a recorded
  reinforcement (praise, direct command, mistake, reversal or miss — the learner's training triples, which read 5;
  `harvest` returns the same ones after pruning) and a row adopted from an organization. `memo maintain` prunes
  once a day per database; the claim of that day reads before it writes, so a day with nothing due takes no write lock.
  A search never prunes (it would make the agent wait): a write's background maintenance and the session brief start
  `memo maintain`. `memo doctor` warns when the retention is shorter than the longer of the two grace periods
  (`MEMO_FOLD_GRACE_DAYS`, `MEMO_DIGEST_GRACE_DAYS`: what offered a memory before that no longer shows it useful).
- **`memo doctor` says what the log is**: off (the default) — it keeps the text of every search, for how long, and
  what it enables; on — how many searches, how old the oldest is, whether an organization receives the queries
  (`MEMO_ORG_SHARE`), and whether the learned reranker trains from it. The setting's documentation says the same.
- **`memo usage` says whose miss a miss was**: a near-duplicate write is now recorded as a ranking miss (a
  search ran in that scope in the last ten minutes and did not offer the memory), offered anyway (it did, and
  the memory was written again), or no search first. It shows how long the log keeps a search, and says when
  there are fewer than 30 searches that the rates are anecdotes (one event moves them by whole points).
- **Folding is all or nothing, and a bad record cannot stop a review (second review round).** If the originals cannot be
  archived, `replace_with_summary` rolls the summary back (it used to commit a summary beside all its visible sources);
  `metadata.lm_fold` is a record any writer can set, so a review now takes a summary only from the same scope, treats a
  non-numeric `into_id` as a summary that is gone, and goes on past a row that raises (it is reported and logged). A write into
  a code-index scope no longer claims a digest slot and starts a `memo maintain` that can only skip it.
- **The lock of `memo maintain` is an `flock(2)`** on `<db>.maintenance.lock`: one run at a time per database, held by
  the running process and released by the kernel when it ends, however it ends — so there is no stale lock to wait
  out, to take over or to race for. A lock file that cannot be made or opened is reported as that (by hand an error,
  in the log with `--quiet`), not taken for another run at work. The maintenance log of an older version is made
  private, and the model-markup defang also covers `<|"|>`-style tokens and drops a NUL.
- **A folded memory is deleted only with a record of it, and a summary that is gone gives it back (third review round).**
  The review writes its audit line to `<db>.maintenance.log` *before* the delete and does not delete when the line cannot
  be written (the log is also refused when it, or its rotated copy, is a symlink); an archive or review error is no longer
  swallowed — `memo maintain` prints "N things went wrong" and the digest does not count a cluster whose originals could not
  be archived. When what a memory was folded into is gone, raw conversation the digest folded into an observation is
  still deleted unless it was ever useful, but a memory folded into a *summary* is given back (restored to the tier it
  had; a tier-0 memory is *kept*, hidden as before the fold), not deleted: the summary was the only copy of what it said.
  `memo maintain` and its log count `kept` beside `restored`.
- **A review decides nothing it could not look up, and nothing from under another run (fourth review round).** A failed
  query used to read as an answer: an observation lookup that failed ("database is locked") made raw conversation the
  observation does hold look unheld and deleted it; a failed count of praise read as "never praised". Both are now
  errors that leave the row as it was, and every change a review makes (the delete, the restore, a correction) re-checks that
  the memory is still waiting for its review — `memory_digest` reviews without the maintenance lock, so two reviews can
  overlap — and is reported, not counted, when it did not happen. The process a run starts no longer inherits the
  caller's sockets (a `memo serve` central restarted within a run's lifetime found its port still bound); the brief's scan
  for due reviews takes the rows the review itself would take, rows from before folds were recorded included; and the
  usage log's prune says when its delete failed. `memo maintain` and its log also report a reranker training that
  failed and a usage-log prune that failed, and a lock file that cannot be made is logged and fails the run.
- **A review trusts neither an id nor a snapshot (fifth review round).** A summary's id is reused once its newest row
  is deleted, so an unrelated memory written afterwards could be taken for "the summary" an original was folded into —
  and the original deleted although its only copy was gone; now the summary has to be a *summary* of the same scope
  that already existed when the original was folded into it. A second archive of an already-folded memory no longer
  writes over its record (the tier it had, where it went, its grace). Every write of a review also checks that the
  memory is still *as it was decided about* (not corrected or folded again by another run since). A log that cannot be
  written ends the pass with one error instead of 200 identical ones, and the digest's own review stops at the run's
  time box (`--max-seconds`: no part is started after it). A `memo serve` central marks its sockets close-on-exec (the
  run it starts used to keep any connection above descriptor 9 open). `memory_consolidate` / `memo consolidate` with no
  scope groups each scope on its own — it used to merge near-identical notes of different scopes into one summary in the
  first one's scope, and hide the other's original; `replace_with_summary` refuses originals of another scope, and
  stamps only the ids it used. `memo maintain` with a missing or unusable `--scope` / `--max-seconds` value is a usage
  error (it used to run with the default), and its line says `review —` when no review ran.
- **A review does not take a hidden summary for a holder, and a preview is the real thing (sixth review round).** A
  summary that had itself been folded into a newer one (hidden, waiting to be reviewed and deleted) still counted as
  "the summary", so its originals were deleted too early; it now counts as gone and they are given back. A row from
  before folds were recorded, once corrected, lost the fact that it is raw conversation and was later restored as a
  visible memory instead of being kept hidden. A record whose date cannot be read no longer passes the reused-id check.
  `fold.run`'s dry run says `restored` where the real run would (a correction that cannot be made is a restore).
  `replace_with_summary` fails closed — an unreadable scope check refuses — and, with no scope given, writes the summary
  into its originals' scope. The digest no longer scans every observation and runs the whole consolidation once per
  cluster: it searches only for a cluster with mistakes behind it and consolidates once per run, and a consolidation
  that fails leaves the rows for the next run. `memo maintain --all` has one time box for the whole run (it used to
  give every scope a fresh one), and `--max-seconds nan` / `inf` are usage errors.
- **Mistakes escalate a memory again (seventh review round).** The digest raises the importance and tier of a cluster with
  mistakes behind it unless an observation already matches it — but "matches" meant "the scope has any observation at
  all" (the search has no cut-off), so once a scope held one observation, escalation stopped for good. It now asks
  whether an observation is as close as `MEMO_CONSOLIDATE_REINFORCE_THRESHOLD` (what the consolidation itself reinforces
  at), and asks every cluster before the consolidation makes an observation out of its rows, so the order of the clusters
  no longer decides, and does it for all of them in one pass over the observations (`consolidate.would_reinforce`). A member
  the digest escalated is no longer folded away in the same run (it used to be hidden at tier 0 and deleted after the grace
  period unless praised): the archive takes only rows still at tier 0. `memo consolidate` documents that it works over every
  scope when none is given. The maintenance queries test the code-index scope before they parse a row's metadata. A
  reversal, a miss or an escalation no longer overwrites a change made meanwhile: the importance/tier write is made only
  if the row still has the tier and importance it was read with. The digest's promotions (tier 1 → 2 by an observation's
  proof, tier 2 → 3 by mistakes) are one statement each, so an observation that absorbed thousands of memories can no
  longer make the digest raise and stop the review after it; and a note stored without a vector (the embedder was down,
  the text too long) is not folded by the digest any more — it used to be hidden, never made into an observation, and
  deleted after the grace period — it stays as it is until `memo reembed`.
- **Escalation follows the mistakes, and a reinforced observation is fresh (eleventh review round).** The digest took
  the tier of an escalated cluster from the member's importance, which is on a 0–10 scale, as if it were a 0–1 relevance:
  a tier-0 row of importance 3 became a core (tier 3) memory on its first mistake. The tier now comes from the number of
  mistakes alone (1 → importance up, tier 0; 2 → tier 1; …) and never lowers the member's own importance. An observation
  the consolidation reinforced kept its old `last_reinforced` in memory, so the trend refresh at the end of the run wrote
  "stale" over the trend it had just set and the digest's promotion skipped the memories it holds; it is now fresh when the
  run ends. A promotion statement that fails is reported in the digest's errors (it was swallowed), and the other one still
  runs.
- **A NaN delta is no number (twelfth review round).** `memory_sense` with `delta_scale: "nan"` (a string `tonumber` accepts)
  sent a NaN through the clamp: a miss on a memory of importance 1 or more went straight to the ceiling (7) and the event was
  not even stored. A NaN delta or id now counts as none (delta 0.5, no id), and an event that cannot be stored no longer changes
  the memory it was about. `MEMO_DIGEST_ESCALATE_ALPHA` is documented for what it sets: how many mistakes raise a memory's tier.
- **The digest reports a query it could not read (thirteenth review round).** When the count of mistakes behind a cluster (or
  the notes themselves) could not be read — a busy database — the digest took it for "no mistakes" and archived the cluster
  unescalated, hiding the note its mistakes had marked. It now reports it in its errors ("mistake counts error: …",
  "fetch tier-0 error: …"), clusters, consolidates and archives nothing that run, and still promotes and reviews; the next
  run does the work. The same held one step on: when `consolidate.process` could not read the rows it was to take (or was
  not configured) it returned a clean, empty result and the digest archived every cluster although no observation had been
  made — the review would later delete those notes. `process` now says so (`failed`, and "consolidate: fetch error: …" in
  its errors, and stays pending), the digest archives nothing and reports "consolidate error: …", and a failed limited fetch is no longer
  retried without its limit. `memory_digest`'s `threshold` is documented as the digest's own grouping, not the observations'.
  The digest's archive also holds only the rows as it read them (sixteenth review round): a note edited — or moved
  to another scope — while the consolidation ran (it can ask a model for a minute) used to be archived all the same, its new
  text in no observation, and the review deleted it a month later as a note nothing holds. The archive now takes a row only
  if it is still at tier 0, in the scope and consolidated; the edited note waits for the next run.
- **A note is not archived before an observation holds it (seventeenth review round).** The review deletes an archived
  note that no observation holds, and three ways led there without a word: an observation that could not be written
  (database busy) still got its notes marked consolidated, archived and, a month on, deleted — the digest reported a clean
  run; a note rewritten while `consolidate.process` worked was marked all the same (its new text in no observation); and
  deleting or rewriting one note of an observation deleted the whole observation, leaving the cluster's archived notes
  with no holder. Now `process` marks a cluster only once an observation holds it, and only the notes unchanged since it
  read them; what it could not do comes back in the digest's errors ("consolidate: insert obs: …") and the notes wait for
  the next run; an observation that goes with its memory gives its archived notes back (`fold.release`), to be digested
  again. An escalation that loses a race with an event re-reads the row and applies.
- **A moved note keeps its life, and a title is an observation's text (eighteenth review round).** A note moved to
  another scope (`memory_update` with `scope`) stayed consolidated, so no digest took it again and the review of its new
  scope deleted it as a note nothing holds; the observation of its old scope went on serving its text there. A move now
  does what new text does: that observation goes (its other archived notes given back) and the note is consolidated in its
  new scope. A note written with a title only was given no observation (an empty text) and was taken again by every run;
  its title is now the observation's text, and a summarizer that gives no text is reported ("synthesize: empty body").
  Giving notes back and deleting their observation are one transaction, bound as one parameter whatever the evidence's
  size.
- **Nothing is made from a read that is out of date, and a failed clean-up is said (nineteenth review round).** A cluster
  of notes now ends in one transaction — the notes are still as `process` read them, the observation is made or reinforced,
  the notes are marked — so a note rewritten, or moved to another scope, while a summarizer worked no longer ends up in an
  observation of the old scope carrying its old text, and a mark that fails takes its observation with it (no proof or
  evidence counted twice at the next run, which also counts only the notes an observation does not hold yet). When an
  observation could not be removed with the memory it came from (a busy database), `memory_delete` and `memory_update`
  answer with a `warning` and stderr gets a line; before, the failure went to a log that did not exist and the
  observation went on serving the text. Moving a note without new text carries its "Preference" companions along; moving or
  editing an archived original shows it again; the members of a deleted observation that are in a higher tier are
  consolidated again. A summarizer's answer of a title and an empty body is the title (it was asked again at every run).
- **An archived original is its own again in one place, and a stale cluster costs no model call (twentieth review
  round; every item reproduced as a user would before it was fixed).** What an edit or a move does to an archived
  original's fold record is now `fold.edit_sets`, the only place that says it: the tier it comes back at is read from the
  record clamped to 0–3 (a record holding 99 gave a tier-99 memory), and the record goes in the same statement as the edit,
  so the note is reviewed on a new clock, not its old one (an edited note taken by the digest again was decided at once).
  A metadata patch on an archived original (no new text) no longer drops its record — the review took the note for raw
  conversation nothing holds — and the statement carries the record itself: through a Lua number its microsecond stamps
  were rounded and stored as reals. `fold.release(ids, scope)` takes the scope its callers are working in, so the
  release of an observation can no longer give back a note of its evidence that has since moved to another scope. A cluster that changed while the
  others were summarized is found out before its model call, not after (one call saved per stale cluster); a cluster whose
  check cannot be read is an error ("could not check the cluster: …"), not a quiet "changed". `memo delete ID` and the MCP
  `memory_delete` (by id) / `memory_update` answers carry the `warning` too, as does a move whose companions could not be carried.
- **An edit is decided on the row as the statement finds it, and a core memory comes back a core memory (twenty-first
  review round; each item reproduced before it was fixed).** The edit of an archived original (tier 0 with a fold record)
  was decided from a copy of the row read before the new text was embedded: a fold that landed meanwhile (another process,
  a slow embedder) left the edited memory at tier 0 with its record and not consolidated — hidden from search and never
  reviewed. The decision is now inside the UPDATE (`CASE` on the row as it is then), which also keeps the stamps of the
  record exact. A core memory (tier 3) that the summarizer folded is shown again at tier 3 (the first clamp, 0–2, lowered
  it); a fold record that is no object is a record all the same (the edit ends it, at an ordinary tier). A list given as
  `metadata` is refused by `memory_update` and `memory_write` from Lua too (it made a patch lose the record of an archived
  original). The docs said a `warning` on a delete means "delete again": a second delete finds no memory and retries
  nothing, so the advice is gone; a delete by filter answers with the count only (said now), and `memo org review remove`
  prints the warning. `consolidate.process` is split into `_reinforce_cluster` and `_synthesize_cluster`.
- **A standing rule you state is stored, not just attributed (Phase 23.1).** `memory_sense` / `memo sense` used to record a
  rule ("always …", "never …") only as feedback on the nearest memory that already existed; with none, the rule was dropped —
  so a rule given in conversation could vanish. Now a sentence that opens with a rule's words (always, never, from now on,
  going forward, make sure, remember to, you must …), in a short turn with no question and no pasted code, that no memory
  already holds (nearest memory closer than `MEMO_SENSE_CAPTURE_SIMILARITY`, 0.6) is stored as a `decision` memory — the
  rule, and what the assistant had just said — once (its marker is in the metadata). On by default (`MEMO_SENSE_CAPTURE`);
  `memory_brief` lists the rules stored in the last seven days, and `memory_delete` removes a wrong one. Corrections stay
  feedback only. The answer gains `captured` / `captured_ids`.
- **Two Claude Code hooks make luamemo the agent's memory without the agent's cooperation (Phase 23.2).**
  `hooks/claude/user_prompt.sh` (UserPromptSubmit) sends each prompt and the assistant's last message to `memo sense` in the
  background — prints nothing, never delays the prompt — so corrections, praise and standing rules reach memory even when the
  agent forgets `memory_sense`. `hooks/claude/block_file_memory.sh` (PreToolUse on Write|Edit|NotebookEdit) denies a write
  under `~/.claude/projects/*/memory/` in a project that has a `.luamemorc` (Claude Code's file memory is invisible to
  luamemo) and names the luamemo tools instead; projects without luamemo are untouched, and the user's own `~/.luamemorc`
  does not count as a project's. Both are in the plugin's `hooks/hooks.json`.
- **`memo agent`, and `memo calibrate` sets luamemo up as Claude Code's memory without any hand configuration (Phase 23.3).**
  `memo agent install` copies the hook scripts to `<data dir>/hooks/claude/` (`~/.local/share/luamemo/` unless `XDG_DATA_HOME` is set; a path a LuaRocks upgrade does not move) and
  merges SessionStart (the brief), UserPromptSubmit (what you say → `memo sense`) and PreToolUse (no file memory in a luamemo
  project) into `~/.claude/settings.json` with `jq` — other hooks and settings stay, in their order; ours are recognised by a
  `luamemo-agent` marker, so a second run changes nothing and an upgrade replaces them (the earlier hand-made guard too); the
  original is kept once as `settings.json.luamemo-bak`. It writes a marked block into `~/.claude/CLAUDE.md`, and moves the
  project's Claude Code memory notes into luamemo (`memo agent import-notes`: kind by the note's type, once each, originals
  to `memory-archive-DATE`, `MEMORY.md` a pointer; nothing moves if a note cannot be read). When the luamemo plugin is
  enabled it ships the hooks, so only the block and the notes are done; a project whose own settings already inject the
  brief gets no second SessionStart. `--with-transcripts` adds PreCompact and PostToolUse. `memo agent status` and
  `memo doctor` report what is wired, stale or missing; `memo agent uninstall` undoes it; `memo calibrate` runs it as its
  last phase (`--no-agent` skips), and does nothing without `~/.claude`. The hooks now share `hooks/claude/_project.sh`
  (a project "uses luamemo" when a `.luamemorc` is found from its directory up, not counting `~/.luamemorc`); a project
  without one costs nothing — no `memo` is started for it.
- **Phase 23 reviewed: every claim run before it was listed; what reproduced is fixed.**
  *Your files:* `import-notes` imports a note again when its text changed (updating that memory), never overwrites a
  file in the archive, archives your own `MEMORY.md` with the notes, writes the pointer only when everything moved, and
  names notes it cannot read; a flat `type:` line in a note is read; a begin marker without an end in `CLAUDE.md` no
  longer makes the next install swallow your text, and uninstall removes only the block and the blank line install added;
  `settings.json` is written through a symlink and keeps its mode (the backup too), and only luamemo's own hooks are
  recognised (another tool's `user_prompt.sh` stays); transcript hooks stay wired on later installs
  (`--no-transcripts` removes them) and `status` checks every script copy. *Learning:* a remark that merely opens with a
  rule word ("Never mind", "Always happy to help"), or a line of a pasted text, is no longer stored as your rule; the
  openers "you have to", "do not ever", "don't ever" and "make sure …" can now be captured; a prompt's credentials are
  scrubbed before they are kept in the signal's note. *Cost:* the hooks no longer probe the embedder for every prompt
  and session start (30 s against 0.4 s with an unreachable embedder), a turn with several signals is searched once, the
  PreToolUse guard answers without starting `jq` for a path with no "memory" in it. *Hooks:* the transcript hooks use the
  pinned `MEMO_BIN`; the guard honours `$CLAUDE_CONFIG_DIR`; a project `.luamemorc` that links to `~/.luamemorc` is not a
  project (memo's rule); the plugin's SessionStart is the same script as the installer's. The `CLAUDE.md` block is
  ~450 characters (it is read in every session of every project).
- **Every client is told luamemo is the only memory store (Phase 23.4).** The core rules the MCP server sends, `SKILL.md` and
  the agent file (kept word for word equal by `test_parity`) gain "**One store:** luamemo is the only place you keep memory
  — not also a memory directory or notes file of your own", and the Learning rule says a standing rule no memory holds is
  stored for the agent. This reaches clients that have no hooks at all.
- **Delta review round (fixes of the Phase 23 review and the documentation audit re-reviewed; 17 proven defects, all fixed).**
  `memo agent install` decided "were the transcript hooks mine?" with a different test than the one that strips them: hooks
  wired by hand as the README describes were deleted by a plain install, and a user's own `pre_compact.sh` switched the opt-in
  conversation capture on. Both now use one definition (a hook is luamemo's by its marker or its own script path, read from the
  parsed settings, in install and in the status check). `uninstall` leaves a `settings.json` without luamemo hooks byte for byte
  as it was (no reformatting, no backup, says "no luamemo hooks") and keeps a symlinked `CLAUDE.md` a link (its target is
  emptied); `import-notes --dry-run` names the unreadable notes; `memo doctor` finds a stale hook copy on a LuaRocks install
  (it is given the shipped `hooks/` as `memo agent` is). Rule capture no longer stores "Always, thanks." or "Never works for me"
  as standing rules. The session-cost figures are re-measured (rules 1,944 B, tool definitions 16,019 B / core 11,072 B, total
  18,301 / 13,354 B; README, mcp/README, eval/README and `baselines.json`); the rockspec description no longer says corrections
  and praise are kept as decisions; hook script headers and a few comments say what the code now does. New guards, each
  mutation-checked: the plugin's `SessionStart` command line, calibrate's Claude Code phase (`--no-agent`, `--dry-run`), the
  agent file's tool list read from its own rules block, and the cases above. The second delta round (the review of these fixes)
  found one defect in them: the rule-capture fix read "the word after the opener" as letters only, so rules like "Always 2 spaces
  for indentation" or "Never 500 on the health route" were dropped; a digit after the opener starts the rule. The third and
  fourth delta rounds found that only ASCII punctuation was skipped after an opener, so "Never… mind", "Always — thanks" or
  "Always ✅ thanks" were stored as rules; whatever is not an ASCII letter or digit after an opener (any mark, arrow, quote,
  emoji, no-break space, or a letter beyond ASCII) is skipped now, with no table of ranges to keep complete. A known limit:
  after a letter beyond ASCII the next ASCII word decides, so "Always é ok usar tabs" (mixed languages, "ok" being a remark
  word) is not stored.
- **Documentation audit: every claim in the guides, the help texts and the rockspec checked against the code, and what was
  wrong is fixed.** The decay example used `importance × e^(−rate × days)`; the weight is `curve(importance) × …` with the
  default `sqrt` curve (formula and numbers corrected). The TEI examples set `MAX_BATCH_TOKENS=4096`, which makes TEI hang
  without an error on a long memory — now 7168 with `AUTO_TRUNCATE`, and `tei.md` points at the shipped compose file
  instead of two stale copies of it. The VS Code agent was told to use `secret_execute` but its tool list left out the secret
  tools (a test now compares the tools its rules name with its list). `memo doctor --json` was accepted and ignored (now a usage
  error); `memo calibrate --write PATH` was overwritten by calibrate's own temp file (now refused) and `--probe-only` printed
  that it recorded settings (the probe is told, so its text is right); the `--multilingual` / `--long` help described scan
  behaviour they never had; `memo agent --help` said calibrate "offers" what it does without asking; the probe text said
  "C toolchain" where a prebuilt GGUF runtime needs none. README: calibrate's fifth step (Claude Code), the 0.4 team-memory
  upgrade step, hook scripts need `_project.sh`, the GGUF runtime download named among the outbound connections, `memo serve`
  accepting `0.0.0.0` / `::`, exit status 2, tier-0 defaults, latency figures labelled by vector size. `mcp/README.md`,
  `SESSION_CONTINUITY.md` and `EMBEDDERS.md`: scope defaults, row truncation, promotion folds tier 1 and up only, the promote
  result is `{ ok, result }`, calibrate keeps embedder keys already set. The rockspec description (what luarocks.org shows)
  now covers the Claude Code integration, on-by-default maintenance (and that it deletes folded originals after a grace
  period), jq / luasec, the GGUF platforms and every embedder adapter; `RELEASING.md` says how to merge benchmark baselines
  and to check the luarocks.org module page, which an upload does not refresh.
- **Removed: the digest's idle timer** (`notify_write`, `should_run`) — nothing started a digest from it since the write
  claims the slot; `MEMO_DIGEST_IDLE_SECONDS` stays registered, documented as unused.
- **Fixed (found by the review round): `store.write_many` merged a raw (tier 0) write into a folded original
  waiting for its review** — the new text went into a hidden row that the review then deletes. Its candidates now
  skip archived rows, as a single write's did.
- **Scheduled work never uses a remote summarizer.** The digest's wording of an observation and the daily summary run only
  on this machine's own model (or none): a user who had set `MEMO_SUMMARIZER_ADAPTER=openai` (or an ollama on
  another host) for `memory_summarize` would otherwise have had memory text sent there automatically after the
  upgrade, since the digest and the summary are now on by default. `memory_summarize` and `memo consolidate` use
  the remote adapter when asked, as before; `memo doctor` says which is which.
- **A stored memory cannot write the model's turn.** Memory text and a user's turns are pasted into the Gemma chat
  template, and the shim reads special tokens: a memory holding `<end_of_turn><start_of_turn>model…` could end the
  turn and write its own. Every `<…>` marker in the text is now defanged before it is wrapped (sensing's prompt too).
- **`memo maintain` and its lock.** A run that finds the lock held puts its slots back to come due in two minutes
  instead of at once (the very next write started another process that found the lock held too, one per write);
  each slot keeps its own interval; one database error in a claim can no longer stop the process's maintenance for
  good; `<db>.maintenance.log` is created private (0600) like the database.
- **Cheaper:** a default search reads a row's `lm_fold` metadata only at tier 0 (the code map's searches paid
  about 10 ms per 22,000 rows for it); a search no longer prunes the usage log at all; the session brief checks its
  once-a-day stamp before it looks for reviews due.
- **Fixed: a miss did nothing to a normal memory, and a reversal wiped out a memory's importance.** Both did
  0–1 arithmetic on importance, which is 0–10 (an ordinary memory is 1). A miss only moved memories below 1, so
  the memory retrieval had failed to bring kept its rank; a reversal set any importance above 1 to about 1 on the
  first event (a 5 became 1.0) and never demoted its tier. A miss now lifts a memory in proportion (1 → 1.25 →
  1.56 …, below 1 toward 1) up to a ceiling of 7; a reversal lowers it in proportion (5 → 3.8) and the tier
  follows importance's own thresholds. Mistake escalation of a digested cluster is unchanged.

### The learned reranker trains itself, where it is chosen

- **`memo maintain` trains each scope's learned reranker in the background** (`--learn`; it is part of the hourly digest run, and
  at most once per scope per `MEMO_LEARN_INTERVAL_DAYS`, 7). It learns from the usage log and the gate (`luamemo.promote`) promotes a
  model only if it beats the current ranking on held-out outcomes; until one is promoted the order is exactly what it was. It acts only
  where `MEMO_RERANK_ADAPTER=learned` and the usage log (`MEMO_FEEDBACK_ENABLED`) are on — the shipped reranker is still `noop` —
  and `MEMO_LEARN_AUTO=false` turns it off. Before, training needed `memo learn` by hand. `memo usage` counts the attempts
  (promoted / rejected by the gate / without enough to learn from) and the scopes with a model in use.

### Defaults that were measured, and maintenance on

- **Maintenance is on by default**, now that it is safe to be: `MEMO_AUTO_DIGEST_ENABLED` is `true` (it was off unless
  `memo calibrate` happened to write it — neither of the owner's projects had it), `MEMO_SUMMARIZER_ADAPTER` is `auto` (the shared
  language model when one is configured and loads, else it joins texts as before) and `MEMO_SUMMARIZER_INTERVAL_SECONDS` is a day
  (one batch per scope per day). All of it runs in the background process; a folded memory is archived and reviewed, never
  deleted outright; the code index is never touched; a search never waits on the model.
- **`MEMO_IMPORTANCE_CURVE` defaults to `sqrt`** (it was effectively `linear`): on the corpus it beat linear on every comparison
  with no regression — overall R@1 63.9 → 65.6, a note's content 22.4 → 46.4, searching eight scopes 44.1 → 62.4 (eval/README.md).
  Stored importances are unchanged; only how much they weigh against a match. `linear` restores the old ranking.
- The thresholds for "the same memory" (dedup, miss, consolidate's merge, the digest's grouping, reinforce) are one value, 0.95.
- `MEMO_NO_MAINTENANCE=1` (set by `memo eval` and the test runner; set it yourself when you run a benchmark runner directly) keeps
  a scratch database from starting a `memo maintain`.

### Maintenance runs beside the agent, never in its way

- **`memo maintain`** (`luamemo.maintenance`) does the maintenance — the digest, one bounded batch of summarizing and the
  review of folded memories whose grace period is over — as a separate process. A write that makes it due only *claims* the
  slot (the atomic row the digest and the summarizer already kept, so at most one run per interval per scope) and starts the
  process, detached and silent: its output goes nowhere (an MCP server's stdout is the protocol), the write returns at once,
  and what it did goes to `<database file>.maintenance.log`. A start that fails gives the claim back; nothing is raised.
  One run at a time per database (`<database file>.maintenance.lock`, an flock: a second run leaves at once; the kernel drops the
  lock when the holder ends) — per file, because the data directory holds every project's database and one project's run must not hold another's up. By hand it prints a line
  per scope; `--quiet` prints nothing, whatever happens. `MEMO_MAINTENANCE_BACKGROUND=false` runs it inside the write as before.
- **The session brief asks for the reviews that are due**, at most once a day, in any scope — a scope nobody writes to any more
  would otherwise never get its folded memories reviewed. With the usage log on and nothing to review, it starts the run
  that prunes the log instead (so the log is pruned by a session that only reads, too).
- **A search never waits on a language model.** The consolidation a search runs inline when memories are pending used the
  summarizer to word each observation; with a model behind it that is a call of tens of seconds inside the agent's search.
  It now takes the best member's body, as with no model; the model's wording is for the background run. Observations are not
  made for `codeindex:` scopes at all.
- `memo doctor` shows whether maintenance is in the background and when it last ran.
- **One process per write, and a slot is never spent for nothing.** A write claims whichever slots are due — the digest, the daily
  summary — and starts one process for all of them (`maintenance.after_write`); two processes would race for the lock, and the loser
  used to exit with its slot spent, so a day's summarizing could be lost. A run that cannot take the lock now puts the slots it
  was started for back, to come due again in two minutes. The lock and the log are per database file (`<file>.maintenance.lock` / `.maintenance.log`): they were
  per directory, and a data directory holds every project's database.

### Folding a memory no longer deletes it: archive → grace → review → delete or correct

- **A memory folded into a summary (`memory_summarize`, consolidate's merge) or an observation (the digest) is archived,
  not deleted** (`luamemo.fold`). It stays in the database, hidden — tier 0, with `lm_fold` in its metadata; no search, `recent`,
  brief or maintenance pass sees it — for `MEMO_FOLD_GRACE_DAYS` (30; the digest's own week is now the same setting, its
  `MEMO_DIGEST_GRACE_DAYS` an override). Why: a summary keeps a quarter or less of the concrete tokens of what it replaces
  (eval/summarizer_bench.lua), and deleting a memory also deleted the record of whether it was useful (its reinforcements and
  the searches that offered it cascaded away).
- **At the end of the grace period it is reviewed** — analyze and compare — against what replaced it: *delete* it if it was not
  shown useful (praise, a direct command, or `MEMO_FOLD_USEFUL_OFFERS` searches offering it — the usage log) or the summary
  keeps `MEMO_FOLD_MIN_COVERAGE` (0.6) of its concrete tokens; *correct* the summary if the memory was useful and the summary lost
  its facts, or the summary was marked wrong since (a mistake or reversal on it): the missing facts are added from the memory's own
  sentences — no model, nothing invented — the summary is re-embedded and the memory goes back to grace; *restore* it if the
  summary is gone (raw conversation the digest folded into an observation that no longer holds it is the one exception: deleted
  unless it was ever useful), or after `MEMO_FOLD_MAX_REVIEWS` (2) corrections — never delete what the summary still cannot
  replace. A tier-0 memory is *kept*: back as it was, hidden like any tier-0 memory, out of every pass. Every
  decision is logged to the database's `.maintenance.log`, a deletion before it happens.
- Fixed with it: the digest's end-of-run purge deleted consolidated tier-0 rows after a week without asking whether they had helped,
  and the digest, consolidate and the summarizer could select code-index rows (importance 0.2 / 0.3 are "light and old"):
  `store.maintenance_where` is now the one predicate every maintenance pass uses — not a replica or org directive, not an archived
  original, not a `codeindex:` scope — and the digest and the review skip the code index.

### Safer maintenance, and a way to measure how importance weighs

- **`MEMO_CONSOLIDATE_MAX_GROUP`** (default 8; 0 lifts it): `memo consolidate` never merges a group of
  near-duplicates larger than this. Its groups are chains (A~B and B~C group all three), and with
  EmbeddingGemma 2 the default threshold chained 251 of the 450 memories of a real scope into one group; a
  summarizer asked to merge that would have folded unrelated memories into one and deleted the originals.
  Such a group is reported (`too_large`) and left alone. (The similarity thresholds became 0.95 in "One source of
  truth for what features share", below.)
- **`MEMO_IMPORTANCE_CURVE`** (new: `linear`, `sqrt`, `log`; `sqrt` is the default, see "Defaults that were
  measured"): how much a memory's importance weighs against how well it matches in ranking. The score is the
  match times the importance, and importances run from 0.2 to 6 (30x), so with `linear` importance decides the
  order and a better match only breaks ties; `sqrt` (5.5x) and `log` (log2(1+x), 11x) compress that.
- **`eval/clustering_probe.lua`**: what a similarity threshold means for consolidate (single link) and for the
  digest (pivot) on the same rows — false merges and duplicates found, per threshold (eval/README.md).

### What retrieval costs the agent: miss rate and bytes to the hit

- **Every benchmark now reports two more numbers beside R@k and MRR** (eval/metrics.lua,
  shared by the LongMemEval, LoCoMo, ConvoMem, MemBench and personalization runners):
  - **miss rate** — the share of questions whose right memory is not in the 10 results an
    agent gets (1 − R@10; a rank past 10 counts as a miss): the agent then searches again,
    greps or reads whole files;
  - **bytes to hit** — what the agent reads before the right memory comes: the compact rows
    1..rank exactly as the MCP server returns them (bodies capped at 2000), mean / median /
    p90 over the questions answered within 10, with a token estimate (bytes / 4) and the
    bytes returned on a miss.
  The row the server returns and the row the benchmarks measure are one function
  (`luamemo.ops.compact_row`). The result JSON keeps its keys; the new ones sit beside them.
- The personalization and MemBench runners take `--embedder gguf` (the in-process GGUF
  embedder), as the others do.

### `memo eval` — the benchmarks on your machine (optional kit)

- **`memo eval status | install | fetch | run | history`** runs the retrieval benchmarks
  here. Tiers: `quick` (personalization, session, codemap — in the kit, seconds, no download), `standard`
  (+ LoCoMo, ConvoMem, LongMemEval oracle) and `full` (+ MemBench, LongMemEval _s, perf).
  Embedders: `mine` (the project's), `hash`, `gguf`, `ollama`, `tei`, local ones only.
  Results are also compared with the published baselines: a drop of 1 point of R@1, or
  10 % more bytes to hit, is flagged.
- **Your last three results, side by side:** a run keeps the newest three results of each
  benchmark × embedder in the project's memory, one memory each in the scope
  `eval:<project>`, out of the project's own searches. It prints them side by side (R@1 /
  R@5 / R@10, MRR, miss rate, bytes to hit) with the change from each result to the one
  before. `memo eval history` shows them without running; an agent can search them. A
  partial run (`--n`) is not kept.
- **The runners never touch your memory:** each one gets a new scratch database and none of
  your `MEMO_*` settings (a learned reranker, a projection or a context size would change
  the numbers); only the GGUF runtime's and the libraries' paths are kept.
- **The kit is optional and checked:** the runners, the personalization set, the fixtures
  and the baselines are not in the rock — `memo eval install` downloads this release's
  `luamemo-evalkit-<version>.tar.gz` from GitHub and refuses it unless it matches the
  SHA-256 the rock ships (`luamemo/evalkit.lua`); `--from CHECKOUT` copies it from a
  checkout of the same version. Datasets come from their own sources with `memo eval fetch
  NAME` — each file checked against the copy the baselines were measured on, the big ones
  only with `--yes`; nothing is downloaded or run implicitly.
- **The `memo-run-eval` skill** (Claude Code plugin) is the benchmark workflow for the agent.
  It checks the kit, asks before installing or downloading, and runs the tier you need. Then
  it shows the table of your last three results and reads it out: what R@1, the miss rate
  and the bytes mean for you, and what changed.
- `memo config unset` removes a setting luamemo no longer reads, e.g. 0.4's `MEMO_DB_URL`,
  which warns on every command; the warning names the command.

### More of what the agent pays for, measured

- **`session`:** what an agent receives from luamemo before its first search: the usage
  rules, the tool definitions (all 27, or `MEMO_MCP_TOOLS=core`'s 16) and the session brief,
  in bytes. It runs `memo mcp` as a client does.
- **`codemap`:** "where is X done?". 40 questions over luamemo's own modules, answered with
  `index_search` against grep. R@k, the miss rate and the bytes read until the right file:
  the result lines `index_search` prints, against whole files read in grep's order.
- **`perf`:** this machine's speed and footprint. Search latency at 1k / 20k / 100k memories,
  query embedding (hash, the GGUF model), writes per second, the MCP server's start and
  first search, its memory (idle, after a search, with the GGUF model loaded) and the
  database's size per 1k memories. Only its own history compares it.
- **`--rerank noop|learned|cross_encoder|ollama:<model>`:** a reranker on the retrieval
  benchmarks, with its own cost per search: time, the model's tokens (Ollama counts them)
  and failed calls. Failures used to be silent, the search keeping its order.
- **`--prompts auto`** (below) and **`--embedder gguf:<model>`** (another GGUF embedding model,
  e.g. `gguf:embeddinggemma-2-Q8_0`). A gguf run on a GPU (`MEMO_GGUF_NGL`) is labelled
  `@gpu`, because its vectors differ slightly from the CPU's.

### Embedding

- **Task prompts (`MEMO_EMBED_PROMPTS`):** asymmetric embedders are trained with one
  instruction before a query and another before a stored text, and luamemo sent neither.
  `none` (the default), `auto` (the model's own: EmbeddingGemma's `task: search result |
  query:` / `title: none | text:`, nomic-embed-text's `search_query:` / `search_document:`), or
  a JSON pair. They are part of the embedding space: switching needs `memo reembed --all`.
- **llama.cpp b11829** (from b9976). EmbeddingGemma-300M's vectors are bit-identical. The
  new tag adds **EmbeddingGemma 2**, and the shim now takes an embedding's width after the
  model's projection: EmbeddingGemma 2 is 512 wide inside and 768 out, and the hidden width
  took its first 512 values. The context defaults to the model's trained length (at most 8K;
  EmbeddingGemma 2 reads 8K, EmbeddingGemma-300M stays at 2K).
- **EmbeddingGemma 2 is the new default GGUF model**, with its task prompts
  (`MEMO_EMBED_PROMPTS=auto`) and a text cap sized to its 8K context (24,000 characters;
  the setup guide and `memo calibrate` write all three). On LoCoMo it goes from R@1 59.0 % to
  61.2 % and its miss rate from 6.9 % to 6.6 %; ConvoMem R@1 92.0 % to 93.6 %; the code map
  loses some (miss 7.5 % to 12.5 %). It takes about 2.5× the CPU time to embed a long text,
  and it needs this release's llama.cpp (a model newer than the runtime now fails with a
  message saying so: `memo gguf install`). **Without its prompts it is worse than the
  300M model.** An existing EmbeddingGemma-300M setup is untouched: its model is still
  found, with no prompts and the same cap, and nothing needs re-embedding.
- EMBEDDERS.md: what a GPU (CUDA build) gains and costs, and the WSL toolkit trap.

### Sensing and reranking

- **Gemma 4 for generative sensing:** the prompt now uses the turn markup of the model's own
  chat template, `<|turn>` for Gemma 4. Every prompt used to be Gemma 3's `<start_of_turn>`.
- **The Ollama reranker no longer lets a thinking model think** (`think: false`). gemma4
  wrote 1,000+ characters of reasoning per search, taking about 10× the time, for the
  same JSON.

### A benchmark corpus of 100,000 real entries

- **`memo eval build-corpus`** builds a luamemo database for benchmarks, kept apart from every
  project: a file named `bench*.db` labelled as one, which the builder refuses to confuse with a
  real database and no luamemo tool is configured to open. It is made by running luamemo's own
  code over real source trees on the machine, not from random text: `memo index ingest` for the
  code of each project (symbol, file and dependency rows, `requires` facts; the Python standard
  library is one huge scope, since luamemo searches one scope at a time and "100k" is only a
  test of scale if a scope is that big), `memo calibrate`'s scan for READMEs, instruction files,
  decision comments and git history, and the owner's own notes for the agent-written decisions,
  plans and facts. Embedded with the configuration you use (EmbeddingGemma 2, task prompts) into
  the real `embedding` column. Resumable per project; takes hours; the generator ships in the
  eval kit, the database never does.
- **Labelled questions** (`--stage queries`): the gold comes from the real structure of each row (a
  symbol's own docstring with its name taken out, the names a file defines, who requires a module,
  a README section's opening sentence, a commit, a note's heading and its sentences), with how much
  the question shares with its answer measured and bucketed. A model rewrites a sample in other
  words (`--stage paraphrase`, cached so it is never asked twice; a rewrite is kept only if it shares
  few words with its answer and none of its identifiers).
- **A simulated history** (`--stage simulate`): the questions replayed in time order through the real
  search with feedback on, and the outcomes written through the real feedback code, by a click model whose
  parameters are explicit and recorded in the database (position bias, praise, corrections, misses,
  label noise). Holdout projects get none. A scope with 200 or more history questions has each asked
  again in later cycles (`--heavy-cycles 6`, `--heavy-min 200`), as a busy project is, so the learning
  curve has points past one pass over the questions.
- **Benchmarks on it:** `scale` (R@k, miss rate, bytes to hit and search time at 100k rows, by category,
  difficulty and source) and `learned` (the learned reranker's learning curve through the real promotion
  gate: the change in R@1 on held-out questions after 100, 1,000 and 10,000 outcomes), plus `task_cost`
  (bytes an agent reads before the file that answers: the code map against grep), `multiscope` (the same
  questions over 1, 2, 4 and 8 scopes, and a project's `repo:` + `codeindex:` pair) and `maintenance`
  (consolidation's cost by working-set size, its redundant rows and what collapsing them does to recall,
  on a copy; digest and summarize as dry runs) — the `corpus` tier. The grep baseline is shared with the
  code-map benchmark (`eval/grep_baseline.lua`). A file question ("which file defines A and B") counts the
  symbols the file defines as right answers along with the file's own row; `--stage dedupe` removes the
  exact repeats a rescan once wrote into the `repo:` scopes (the rescan now refreshes them in place —
  `write_many` appends unless the call passes `dedup_strategy`, whatever its rows ask for). The `learned`
  curve clears the reranker's in-memory weights between its points (it had scored all three with the first
  point's weights).
  Without the database they are skipped, said once, and everything else runs as before.
- `index.ingest` takes `select_files` (a sample of a huge tree); `memo calibrate`'s scan is a function
  (`luamemo.cli.calibrate.scan`) that returns the rows it would write, touching nothing.

### Fixes

- **`memo calibrate` never scanned the git history of a repository with fewer than 200 commits.** It asked
  git for `HEAD~200..HEAD`, which is an error in a young repository, and the error was dropped: luamemo's
  own repository (58 commits) got none. It now reads the newest 200 commits.
- **The same search gives the same order every time.** When the temporal leg fuses its
  rankings, two memories can score exactly the same: one 1st and 2nd, the other 2nd and
  1st. That tie was ordered by Lua's hash order, which changes from process to process,
  so a memory's place in the results could swap between runs. Now the first ranking's
  order decides. The benchmarks found it: ConvoMem's R@1 moved by about 0.1–0.2 points
  between identical runs.
- **A GGUF shim built before 0.5.0 is recognised.** That shim fails on any text longer than
  the model's context; 0.5.0's truncates it. An upgrade keeps a shim built next to the
  modules, since it was never part of the rock. Writes of long texts then failed with a bare
  "embed failed", and `memo gguf status` said "loads". Now the status says the shim is too
  old, and the error names the fix: rebuild it with `build.sh`, or `memo gguf install`.

### Release

- The release builds the eval kit (`eval/release/eval_kit.sh`), writes its checksum into the
  release commit (`eval/release/write_evalkit.lua`) and attaches it. Tested against a local
  asset; 0.5.2's release is the first real run.

## [0.5.1] — 2026-10-18

### macOS

- **luamemo finds Homebrew's libraries itself:** on Apple silicon Homebrew installs
  outside the system's library search path, so after `brew install libsodium` luamemo
  said libsodium was not found unless `MEMO_LIB_SODIUM` named it. It now also looks in
  `/opt/homebrew/lib`, `/usr/local/lib` and `/opt/local/lib` (MacPorts).
- **Install with Homebrew's LuaRocks:** it is for Lua 5.4 — `luarocks --lua-version 5.1
  --lua-dir "$(brew --prefix luajit)" install luamemo` (README).
- `memo` read a `.luamemorc` value with an escaped quote (`MEMO_X='it'\''s'`) as `it\'s`
  under bash 3.2, macOS's own.
- `memo calibrate` found no file types in a project on macOS (its scan used a GNU sed
  pattern), and `memo calibrate --role org` stopped after the status, before the
  "Next:" steps: the LAN address lookup (`hostname -I`) is Linux-only, and its failure
  ended memo. macOS asks `ipconfig`; no lookup can end memo — nor, on Linux, a logged-out
  `tailscale`.

### Development

- The test suite runs on macOS: the runner and the tests use GNU or BSD tools
  (`timeout` / `gtimeout`, `stat -c` / `-f`, `script -qec` / `-q`) through
  `eval/tests/_harness.lua`; the macOS CI job passes. A failed CI run uploads its
  per-file test logs.

## [0.5.0] — 2026-10-18

luamemo is now an MCP server with a local database: private memory for AI
agents, set up and governed with the `memo` CLI. No database server, no
password, no Docker.

### ⚠ New foundation: SQLite through LuaJIT, libsodium (set each project up again)

- **No database server.** Each project's memory is one SQLite file in
  `~/.local/share/luamemo` (`$XDG_DATA_HOME/luamemo`; directory 0700, files 0600),
  reached through LuaJIT's FFI; several processes (the MCP server, `memo`, the
  hooks) use it at once (WAL). `MEMO_DB` names it — a name in the data directory or
  a path; `memo calibrate` gives each project its own (`<dir>-<checksum>`, `--db`
  to choose). Nothing secret is left in `.luamemorc` or an MCP client config.
- **LuaJIT is the only interpreter** (Lua 5.1 – 5.5 support is gone; Windows
  through WSL). Two system libraries: libsqlite3 ≥ 3.35 (FTS5, JSON) and
  libsodium ≥ 1.0.18 — found by their versioned names, or where
  `MEMO_LIB_SQLITE3` / `MEMO_LIB_SODIUM` point; a missing one is named with the
  package to install. `memo ping` shows which copies it loaded.
- **Search is exact at every size**: every vector in scope is scored (float32
  BLOBs), and the candidates are the vector top-N plus the full-text top-N.
  Full text is FTS5 ranked with Postgres' cover-density `ts_rank_cd`,
  reimplemented as an FTS5 function (BM25 measured 0.7 points worse). Recall is
  unchanged: on the same vectors, every benchmark within +0.4 / −0.1 points of
  the Postgres store (README → Benchmarks). Search is faster: 1,000 memories
  3.9 ms (was 136), 5,000 18.3 ms (was 167), 100,000 233 ms.
- **One embedding space per database**: the first vector fixes the dimension; a
  vector of another size is refused, naming `memo reembed`. `memo reembed --all`
  re-embeds every scope (an org replica re-syncs) and the database moves to the
  new size when it's done.
- **An embedder that rejects an input as too long no longer loses the memory**:
  the text is halved and retried, the memory flagged `was_truncated` with its
  full text kept; one still refused is stored without a vector (found by its
  words) and the write says so. The in-process GGUF embedder fed llama.cpp an
  unfilled token buffer for an over-long input ("failed to initialize batch") —
  fixed in the shim, which also reports truncation.
- **The vault moved into the database** (`lm_secrets`): XChaCha20-Poly1305 with
  each value bound to its name, writes in a transaction (two processes storing at
  once lost a write before). Its key is `~/.config/luamemo/vault.key` — the first
  `memo secret-store` creates it — or `MEMO_MASTER_KEY_PATH` / `MEMO_MASTER_KEY_ENV`.
  `MEMO_SECRETS_FILE` is gone.
- **Crypto is libsodium** (the pure-Lua X25519 / Ed25519 / AES are gone).
  Identities carry over: existing device keys, fingerprints and pairings stay
  valid.
- **New:** `memo backup [PATH]` (a consistent copy while in use, 0600; says the
  vault key and keyring aren't in it), `memo export` / `memo import` (JSON Lines:
  memories and facts; vectors reused when the embedder matches, else embedded
  again; a second import of an export adds nothing; one memory per line from any
  tool), `memo calibrate --db`.
- **Removed:** PostgreSQL, pgvector, the brute-force and LSH backends and their
  settings, `memo migrate`, the schema files and migrations, `MEMO_DB_URL`, the
  `pgmoon` dependency, `memo doctor --setup`, calibrate's `--hosted`,
  `--no-migrate`, `--docker-compose`. luamemo warns about an old setting name and
  says what replaced it. `hooks/cursor/pre_compact.sh` is gone too: it targeted a
  hook interface Cursor doesn't offer and couldn't be tested — Cursor gets
  luamemo through MCP; a Cursor hook is a future goal.
- **No automatic migration from 0.4** (pre-1.0). There is no database server, no
  `memo migrate` and no `MEMO_DB_URL` any more — luamemo warns about the old names and
  says what replaced them. Per project:
  1. Install this version (LuaJIT + SQLite + libsodium, README → *Install*) and run
     `memo calibrate` — it creates the project's new database.
  2. To bring the old memories along, export them from Postgres as JSON Lines and
     import them (they are embedded again; facts keep their link to their memory):

     ```bash
     psql -At -d your_old_db -c "SELECT row_to_json(m) FROM (SELECT id, scope, kind, title, body, tags,
         metadata, importance, decay_rate, created_at, updated_at FROM lm_memories
         WHERE scope LIKE 'repo:my-app%') m" > memories.jsonl
     psql -At -d your_old_db -c "SELECT row_to_json(f) FROM (SELECT 'fact' AS type, scope, subject,
         predicate, object, valid_from, valid_until, source_memory_id AS memory FROM lm_kg_facts
         WHERE scope LIKE 'repo:my-app%') f" >> memories.jsonl
     memo import memories.jsonl --dedup skip     # --dedup skip: running it twice adds nothing
     ```

  3. Secrets: store them again with `memo secret-store` (the old vault file isn't read).
  4. Team memory: org tokens are gone and an old org database isn't converted. On the
     central run `memo calibrate --role org --org-name NAME`, then `memo org directives
     ./standards` (directives aren't carried over) and `memo serve`. Each dev runs `memo
     calibrate --org-url URL --org-fingerprint FP`, reads the pairing code to the admin,
     who runs `memo org devs approve <CODE>` ([FEDERATION.md](FEDERATION.md)).

  Tiers now follow importance (`< 0.3` → 0 · `< 5` → 1 · `< 9` → 2 · `≥ 9` → 3), so
  imported memories land in the tier their importance gives them. (This recipe was the
  README's *Upgrading from 0.4* section until the README was shortened.)

### The Lua API is internal — every capability is on `memo` and MCP

`require("luamemo")` is no longer documented or promised to other programs; the
CLI, the MCP server, `memo serve` and the maintenance are built on it. Everything
it could do is reachable from `memo` **and** an MCP tool (a parity test keeps it
so); people change settings, agents only read them. The operations both offer —
search, recent, update, embed, maintenance, learning — read their arguments in one
place (`luamemo/ops.lua`), as text from `memo`'s flags or typed values from MCP, so
the two surfaces can't drift apart.

- **Settings:** one registry of every setting (87) — `MEMO_<NAME>` in the
  project's `.luamemorc`, `~/.luamemorc` (now read by `memo` too) or the
  environment. `memo config list | get | set | unset | check | trust` checks a
  value before writing it; `memo config list --markdown` generates
  [SETTINGS.md](SETTINGS.md) (a test keeps the two equal). The MCP server reads the
  `.luamemorc` files itself (the client's environment wins); `memory_status
  {details}` lists every setting and where it came from. A mistyped embedder,
  dimension, role or org-share value stops luamemo instead of falling back; an
  unknown `MEMO_` name is named with the closest setting. 39 options that only the
  Lua API reached are settings now — authenticated embedders, the cross-encoder
  reranker, the LLM summarizer, dedup, search boosts, defaults.
- **Settings files are data; a project's must be memo's own or trusted.** `memo`
  used to `source` the project's `.luamemorc` as shell, so a cloned repository could
  run code on any `memo` call (the session-start hook's included); and the MCP server
  reading project files would have let a committed one redirect the embedder.
  Values are now parsed, never run, and a project's `.luamemorc` memo didn't write —
  committed to git, or in a downloaded folder (a zip, a tarball), or edited by hand —
  is ignored until `memo config trust` (checksum per machine; a changed file needs
  trusting again; memo's own writes keep it trusted). A downloaded project's file
  could otherwise point the embedder at its own server, with the vault's keys in the
  headers (`{secret:NAME}`). An ignored file is named in `memory_brief` and
  `memory_status`, so the agent tells the user — its memories would otherwise go,
  unsaid, into the user's own database.
- **A project's settings never name code to run.** `MEMO_LUA` (the interpreter memo
  runs), `MEMO_LIB_SQLITE3`, `MEMO_LIB_SODIUM` and `MEMO_GGUF_SHIM` (libraries
  luamemo loads) come only from the environment and `~/.luamemorc`: from a project's
  file, a downloaded folder's `MEMO_LUA='./tools/x.sh'` ran its own script on
  `memo brief` — that is, when the folder was opened with the plugin installed.
- **Credentials in headers come from the vault:** `{secret:NAME}` in
  `MEMO_EMBEDDER_HEADERS` / `MEMO_RERANK_HEADERS` / `MEMO_SUMMARIZER_HEADERS` is
  filled in when the request is made and masked in errors; `memo config set`
  refuses a plain-text credential, and calibrate prints the recipe when an
  embedder answers 401 / 403.
- **MCP: 27 tools** (was 22): `memory_summarize`, `memory_learn` (run / status /
  rollback), `memory_embed`, `memory_tune_weights`, `memory_brief`.
- **Facts come with every search.** `memory_search` and `memo search` return the
  knowledge-graph facts the query is about (current value, since when, the
  previous value) next to the memories — no separate fact tool. Measured on a
  project memory full of outdated notes: with facts recorded, Gemma 4 e4b went
  from 60 % to 94 % correct and llama3.1:8b from 44 % to 77 %; a separate fact
  tool changed little (small models rarely called it, and guessed the names
  wrong when they did). Agents still can't write facts (they recorded stale
  ones); people and their scripts do, with `memo kg`.
- **More per-call options on MCP:** `memory_delete` deletes by filter after a
  preview and a 5-minute confirmation token; `memory_write` takes `items` (up to
  100), `created_at` and `tier`; `memory_search` takes `metadata_filter`, `rerank`,
  `hybrid_weights`, `min_score` (now a real cut-off) and `tier_max`;
  `memory_recent` takes `kind` and `offset`.
- **CLI:** `memo kg assert | query | invalidate | timeline`, `memo embed`,
  `memo tune-weights` (the best search blend for a scope — `eval/tune_weights.lua`
  is gone, and it embedded with `hash` whatever the database used), `memo delete
  --scope … [--kind] [--meta] [--yes]`, `memo learn --status | --rollback`,
  `memo write --created-at | --tier`, `memo search --scopes a,b | --metadata-filter |
  --min-score | --rerank | --hybrid-weights`; `--metadata` is parsed as JSON.
- **Summarization without OpenResty:** with `MEMO_SUMMARIZER_INTERVAL_SECONDS`
  set, writes summarize old, light memories at most that often (as auto-digest
  does).

### Connecting MCP clients: `memo mcp`

- **`memo mcp [--project PATH]`** runs the MCP server with the project's settings,
  found as for every `memo` command — so a client's entry is the same everywhere
  and holds nothing secret: `{"command": "/path/to/memo", "args": ["mcp"]}`.
  `memo mcp --print-config` prints it (the `mcpServers` and VS Code `servers`
  shapes, and the `claude mcp add` line). It finds `mcp/server.lua` next to itself
  in a checkout, or in the LuaRocks tree it was installed in.
- **The project is found from any subfolder:** the nearest directory upward that
  holds a `.luamemorc` (never the home directory's own `~/.luamemorc`, the user
  file); `memo calibrate --root DIR` / `memo mcp --project DIR` name one and win
  over `MEMO_PROJECT`.
- **No settings → the server still starts**, and every tool answers with what to
  do (run `memo calibrate`, pass `--project`, or trust a committed `.luamemorc`).
- **`~/.memorc` is no longer read:** `memo calibrate` moves its settings into
  `~/.luamemorc` (a setting already there is kept) and removes it; until then every
  command says so.
- **`memo calibrate` writes the generic entry** for VS Code (`.vscode/mcp.json`,
  `--project ${workspaceFolder}`), Cursor and Claude Desktop (one entry per project,
  its folder pinned), replaces the entries it wrote before (`luajit …/mcp/server.lua`
  with `MEMO_*` settings in `env`) and keeps one you wrote yourself; it always
  prints the entry for other clients. It no longer copies settings into client
  configs: a setting the server needs that only your shell sets (e.g. `MEMO_CA_FILE`,
  `MEMO_ORG_IDENTITY`) is offered for `.luamemorc` instead. The Claude Code plugin
  starts `memo mcp`, and its session-start hook no longer runs `~/.luamemorc` as
  shell (memo reads it).
- **MCP 2026-07-28** (stateless: `_meta` on every request, `server/discover`,
  `resultType`, caching hints, error -32022 for an unknown version) alongside the
  `initialize`-based 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 — each client
  at its own version (was: 2024-11-05 for everyone); JSON-RPC batches are answered;
  a line that isn't JSON gets a parse error instead of silence.
- **Usage rules in the connection:** the server sends `mcp/instructions.md` as MCP
  `instructions` — start with the brief, search before answering, write as you go,
  keep secrets out of the chat, leave approvals and settings to people — so a
  client without luamemo's skill, agent or hooks still knows how to use it. The
  skill and the agent carry the same rules, word for word.
- **`memory_brief`** — the session brief (`memo brief`) as a tool, for clients
  without hooks.
- **Old clients are named:** the server records each client's name, version,
  protocol and capability names (`~/.config/luamemo/clients.json`); `memo doctor`
  and `memo calibrate` name a client too old for the usage rules (before
  2025-03-26), and the first brief of a session tells the agent.

### Fewer tokens per session

- **The tool list is 39 % smaller** (24 KB → 15 KB of JSON, every tool kept): the
  descriptions no longer repeat the usage rules the server sends once as instructions.
  `MEMO_MCP_TOOLS=core` offers only the 16 everyday tools (10 KB); the others stay on
  `memo`.
- **Compact answers:** `memory_search` / `memory_recent` / `memory_get` rows leave out
  the scoring internals (`vec_score`, `fts_score`, `weight`, `decay_rate`, …) and empty
  fields — a 10-result search went from 4.5 KB to 2.5 KB; `verbose: true` returns whole
  rows. `memory_write` and `memory_update` answer with the memory's id, scope, kind,
  title and tier (and a `warning` when the store kept it otherwise) instead of echoing
  the text they were sent — an update of the importance alone sent the whole body back
  (2.3 KB → 95 bytes); `memory_status` no longer repeats the total in every scope's row.
- **A long memory doesn't cost its whole length in every search:** in `memory_search` /
  `memory_recent` rows a body is at most 2,000 bytes (`truncated`; `memory_get` has it
  whole). And the capture hooks save at tier 0 — the digest's raw input — so their
  conversation chunks stay out of searches: at tier 1 a search without a scope returned
  them whole (three saves: 30 KB, about 7,700 tokens). Tier 0 now stays out everywhere an
  agent reads: `memory_recent` hides it as search does (`tier_min`; a session scope's
  newest 20 were all transcript chunks — 27 KB → 1 KB), `memory_promote` leaves it out of
  the summary (a session's chunks made a 122 KB "summary" searches then returned; they
  stay for the digest), a search no longer distils it into observations (they got past
  its tier filter), and its lines no longer become "User has mentioned …" memories at
  tier 1 (the assistant's lines among them).
- **No answer says the same thing twice:** with the default summarizer an observation is
  a memory's own text, appended after that memory in the same search; one repeating a
  result is left out.
- **Org searches without the bookkeeping:** compact rows leave out luamemo's own metadata
  (`lm_org_id`, sync clocks, proposal links) and an org memory's `proposers` — people's
  e-mail identities, sent to the model on every call; together half of an org search's
  answer (4.1 → 2.2 KB for 10 results). `verbose` keeps them.
- **Code-map answers are plain text:** `index_search` / `index_outline` /
  `index_explore` / `index_status` sent their lines inside JSON
  (`{"ok":true,"text":"…\n…"}`, `index_status` its counts twice), every line break and
  `/` escaped; they now send the text itself (2–4 % smaller). JSON answers no longer
  write `/` as `\/` (lua-cjson does), a character per path or URL separator.
- **Less work per write and search:** a batch write's duplicate check scores the
  stored vectors in place, as a single write does (it unpacked up to 1,000 of them
  into Lua tables); the facts lookup that comes with every search skips code-map scopes
  and asks SQLite only for the facts naming a query word (it scanned a scope's 1,000
  newest in Lua); the observations every search consults are scored where they are stored,
  not unpacked into a Lua table each per search (12.7 → 3 ms at 482 observations, the same
  results) — and so are they when the first search after a write consolidates it (8.2 →
  2.7 ms at 486 observations, 36.6 → 7.1 ms at 1,575; the same observations reinforced
  or made). `memo write` / `search` / `recent` build their request with one `jq`
  instead of one per option (jq 1.6 or newer).
- **Half the embedder calls:** a new observation the default summarizer makes is a
  memory's own text — it was embedded again (one more call per memory written, all
  inside the first search after the writes: 101 calls after 100 writes); it now takes
  that memory's vector. On a paid embedding API, that was the cost of every write twice.
- **An org central answers a dev's push in constant time:** its lookups by proposal ref
  (each status check, withdrawal and proposal) matched inside every proposal's
  proposers list — 22 ms a ref at 20,000 proposals, 1.1 s for a push's 50 checks while
  the central served one request at a time. An indexed mirror (migration `005`, kept by
  triggers) answers them: 0.3 ms a ref, whatever the count.
- **`memo index ingest` runs ctags once per 200 files** (Go, Rust, Java, … — the
  languages without a built-in parser), not once per file: 200 Go files index in 0.3 s
  instead of 1.3 s.
- **Indexing a big project no longer slows down with its size:** `memo index ingest` /
  `update` replace each file's rows by its path, and nothing indexed the path — every
  file searched the whole code map (2,000 files: 47 s; now 6.7 s, ~3 ms a file however
  large the map). `index_outline` read every symbol of the project to find one file's
  (59 ms at 5,000 files; now 0.1 ms), as did `index_explore` per neighbouring module.
  A new index (migration `004`, applied when a database is next opened) answers these;
  metadata filters on text (`memory_search` / `memory_delete`) can use it too.

### Install, CI and releases

- **`luarocks install luamemo` works with the LuaRocks systems package.** The
  rockspec required `luajit >= 2.1`, which a LuaRocks running on Lua 5.1 (Debian's
  and Ubuntu's `apt install luarocks`) can never provide, so the rock didn't
  install. It now depends on `lua ~> 5.1`; `memo` runs LuaJIT itself.
- **The rock carries every module:** the rockspec is generated
  (`eval/release/rockspec.lua`). 0.4.1's hand-kept list missed 16 modules; a test
  keeps the two equal.
- **A `--local` or custom LuaRocks tree works without `luarocks path`:** `memo`
  finds its modules in the tree it's installed in.
- **The in-process GGUF embedder without a compiler:** each release ships a
  prebuilt runtime for Linux x86_64 and macOS arm64 (the shim plus llama.cpp b9976).
  `memo calibrate` offers it and `memo gguf install` gets it. The download is
  checked against the checksum the installed rock carries; `memo gguf status`
  shows what is in use.
- **CI on every push** (GitHub Actions): the suite on Ubuntu, with and without
  lua-cjson, then a smoke test of the rock installed into a fresh tree. A
  **Release** workflow runs the checks, CI and the GGUF runtimes, tags the release,
  smoke-tests the packed rock, creates the GitHub Release and uploads to
  luarocks.org on request. See [RELEASING.md](RELEASING.md).
- **New tests:** live Ollama / TEI embedders (`test_embedders_live`, skipped when
  nothing answers), the installed rock (`test_rock`), the rockspec, the prebuilt
  GGUF runtime.

### Security

- **`memo secret-store` put the secret on a command line:** the value went to `jq` as an
  argument, readable by any local user while it ran (`ps`, `/proc/<pid>/cmdline`). It goes
  on stdin now.
- **A project's own Lua files could run as luamemo's (0.4.x and earlier — update).**
  LuaJIT searches the working directory first (`./?.lua`, `./?.so`), and `memo` put
  `./?/init.lua` in front as well. So in a project holding a `luamemo/init.lua`, a
  `cjson/safe.lua` and the like, that file ran instead of luamemo's code: from any
  `memo` command, from an MCP server started in the project, and from the Claude Code
  plugin's session-start hook as soon as the project was opened. `memo`, `memo mcp`
  and the server now keep only absolute entries on the module paths; a test keeps it
  so.
- **`secret_execute` can't hand a secret, or a credential file, to the agent.** The
  response is masked (the value as sent, URL-encoded and JSON-escaped — a server that
  echoes the request used to return it) and bounded (MCP: 64 KB by default, up to
  1 MB with `max_bytes`; `truncated` says so). Files the MCP tool uploads must be
  regular files inside the project (symlinks resolved), never hidden or credential
  files (`.env`, keys, `.luamemorc`, …), at most 50 MB together, and none when the
  server runs outside a project. Before, any path relative to the server's working
  directory was read. A multipart field name or content type can't carry a line break
  into the part's headers.
- **Credentials are scrubbed from every memory before it is stored.** The capture
  hooks now really save the conversation (see Fixed), so a key pasted into the chat
  would have been kept and come back in every search. Private-key blocks (also cut
  off), JWTs, tokens with a known prefix (`sk-`, `ghp_`, `AKIA`, `xoxb-`, …), Bearer /
  Basic credentials, URL credentials and `password=…`-style values that mix letters and
  digits become `[redacted]` — in the title, the body, tags and metadata, however the
  memory is written (MCP, `memo`, hooks, import, updates). Commit SHAs, UUIDs and code
  are left alone. The hooks hand the
  conversation to `memo write --body -` on stdin, not on its command line, where `ps`
  shows it to other users. The org-proposal filter shares the scrubber's list of key
  formats, so the central now also refuses proposals holding GitLab tokens or Basic
  credentials.
- **An agent can't replace or silently delete a stored secret.** Over MCP,
  `secret_store` adds new secrets only (replacing one is `memo secret-store`), and
  `secret_delete` takes two calls — a preview with a confirm token, then the delete.
- **HTTPS is TLS 1.2 or newer** (1.1 was still allowed; RFC 8996 deprecates it).
- **`memo import` can't plant facts in a dev's org replica:** an imported fact for the
  read-only `org:` scope was inserted (`memo kg add` refuses it), and searches reported it
  as the org's current truth. Such a line is now refused, by line number.
- **`memo calibrate`'s project scan quotes the project's path:** it went into `find`
  as it is — a directory named `x$(…)y` (a downloaded archive's) ran that command, and
  one with a space in its path scanned nothing.
- **Smaller hardening:** credentials in URLs (`user:password@`, `?key=…`, `&access_token=…`)
  are masked wherever luamemo shows a URL, `memory_status` details included; the
  capture hook keeps its cooldown file in `~/.cache/luamemo/hooks` (0700), not the
  shared `/tmp`; an MCP client's name and version are stored and printed without
  control characters; every private file luamemo writes (settings files, the trust
  list, the org registry, the client record) is created 0600 from the start — none
  is world-readable for the instant between writing and `chmod` any more — under a
  random temporary name; a symlinked `~/.luamemorc` (a dotfiles manager's) is written
  where it points, while a project's settings file that is a symlink is left alone (a
  downloaded folder could point it at any file of the user's, and writing through the
  link would rewrite that file); the CI and release workflows pin GitHub's actions by
  commit.

### Fixed (found during the rebuild)

- **Opening a database no longer changes the mode of its directory.** luamemo made
  whatever directory held the database 0700: `MEMO_DB=/tmp/x.db` locked down `/tmp`,
  a relative path the current directory, a path under `/dev/null` `/dev/null` itself
  (other programs then failed to open it). Only a directory luamemo creates is 0700
  now; the default data directory still is.
- **Without lua-cjson, the learned reranker and the projection trainer failed to
  load**, as did several benchmark scripts: they loaded `cjson` directly, but
  lua-cjson is optional. They now use `luamemo.json` (lua-cjson when installed,
  else the bundled dkjson); a test keeps it that way. Found by the first CI run on
  a clean machine.
- **The bundled JSON fallback now encodes like lua-cjson.** It treated a numeric
  field `n` as an array length (metadata `{n = 7}` was written as seven nulls) and
  wrote an empty table as `[]` (MCP capabilities went out as `"tools": []`).
- **`memo write` without `--scope` ignored the project's `MEMO_SCOPE`.** The memory
  landed in `global`, where the agent's searches, scoped to the project, never
  found it.
- **MCP results encoded an empty list as `{}`** (search, recent, secrets, diary);
  they now return `[]`.
- **The Claude Code capture hooks never saved a conversation.** They read
  `CLAUDE_TRANSCRIPT_PATH` / `CLAUDE_SESSION_ID`, which Claude Code doesn't set
  (it passes the hook input as JSON on stdin), and a transcript shape it doesn't
  write — given the variable, they saved "ASSISTANT: " lines with every word lost.
  They now read stdin and Claude Code's transcript (text only — no tool calls,
  tool results, meta or subagent lines); they also needed `MEMO_DB_URL` and
  printed `memo write`'s output.
- **`memo` run outside its checkout loaded no luamemo — or an older installed
  copy.** It now puts the modules next to it first (as the MCP server does), so
  a plugin's clone works from any project.
- **The plugin's session-start hook failed on a fresh clone**: git checks
  `cli/memo` out without its executable bit; the hook now runs it with `bash`.
- `memo summarize --weight-threshold` was ignored; digest ignored
  `MEMO_CONSOLIDATE_THRESHOLD` (always 0.80); `MEMO_RERANK_EPSILON` never reached
  the learned reranker.
- A metadata filter with a value it couldn't compare was silently dropped — a
  bulk delete would have matched the whole scope. Booleans are compared now;
  anything else is refused.
- `memo kg … --at` refused Unix seconds; `memo search` / `recent` / `kg query`
  printed `"results": {}` instead of `[]` when nothing matched.
- A search's `facts` never included a fact older than the scope's 1,000 newest.
- **Search got slower with every memory in the scope:** its text step let SQLite walk
  every row of the scope and run the full-text match per row (a plan chosen for the bound
  `LIMIT ?`) — 0.5–2 s a search at 5,000 memories, whatever matched. It now starts from
  the full-text index: about 15–25 ms. And a batch write's duplicate check sorted the
  whole scope to find its newest candidates: a new index (scope, updated_at) — migration
  `003`, applied when a database is next opened — reads them directly (28 → 7 ms at 5,000
  memories). And the first search after a bulk write ran the whole pending consolidation
  inline (clustering every new memory: 9 s after 5,000 rows); a search now consolidates
  at most 100 of them, the rest over the next searches (or `memo digest`).
- **Every MCP tool checks its arguments against its own schema** before it runs: a
  wrong-typed argument (an object as a scope, a number as the diary's agent name, null for
  a required field) was a Lua error in the handler — 45 bare "Internal error"s across 9
  tools in 720 wrong-typed calls; each is now a tool error naming the argument. A number
  for a string, `"5"` for a number and `"true"` for a boolean are taken as meant; JSON
  text for an object or a list is parsed by the tool, as before. A list or an object
  holds at most 200 entries unless its schema says otherwise: 10,000 scopes or
  metadata-filter keys overran LuaJIT's argument limit or SQLite's expression depth.
- **A wrong-typed field in a write gave a bare "Internal error":** an object or a null as
  the title or body crashed deep in the store, a string as metadata surfaced a raw SQLite
  message. Each is now refused with what is wrong (`body must be text`, `metadata must be
  an object`, `tags must be a list of words`); a number is taken as text.
- **A malformed answer from an LLM reranker failed the whole search:** an index like `2.5`
  passed the range check and crashed it, and an error an adapter raised escaped too. Such
  an index is refused, and search falls back to its own ranking whenever the reranker
  fails (as documented — reranking is best-effort).
- **Text cut to a length could end inside a character** (`decisão` → `decis` + a stray
  byte): titles calibrate makes from commit subjects, index rows, sensing notes, the brief,
  `index_search` docstrings, and text sent to embedders, rerankers and summarizers — which
  may refuse what isn't valid UTF-8. Every cut ends on a character now (`util.cut_utf8`),
  and whatever the MCP server sends is valid UTF-8 (a stray byte from an earlier version
  goes out as U+FFFD).
- `memo calibrate` read a hand-edited, double-quoted value (`MEMO_DB="…"`) with its
  quotes: it had a reader of its own that knew single quotes only.
- A batch write (`memory_write` with `items`, dedup `update`) lost text: of two
  near-duplicates in the batch, the second was reported merged into the first but its
  body never stored; with a first one that had no body, the batch failed.
- `memo write` / `update` / `search` / `recent` looped forever when the last option
  had no value (`memo write --title`); they now exit 2 with a message.
- A dev whose embedder changed size could never finish the switch (the replica
  re-sync and `memo reembed` waited on each other).
- `memo reembed` left a scope's observations (what consolidation distils from its
  memories) in the old embedder's space: after a switch of size no search found them
  again. They are re-embedded with the scope's memories now (`observations` in the result).
- **A deleted memory went on reaching agents:** consolidation distils observations from
  memories, and with the default summarizer an observation is a memory's own text — after
  `memory_delete` (a confidential note, say) searches still returned it, and after
  `memory_update` the old text came back beside the new. An observation now goes with the
  memory it came from (a delete, a delete by filter, new text), and so do the
  "Preference: …" memories written from its text; an updated memory is consolidated
  again. `memory_get` of a missing id says "not found" (it said "Error: nil").
- **Acting on an observation reached another memory:** a search's observation rows carried
  their own table's id as `id`, which `memory_get` / `memory_update` / `memory_delete` read
  as a memory id — an agent deleting "that result" deleted an unrelated memory, in any
  scope. They carry `observation_id` now. And a search filtered on `kind`, metadata, time
  or tier no longer has observations appended whatever the filter (they have none of
  those); `min_score` holds for them too.
- **A decision could vanish into a hook's transcript chunk:** a write nearly the same as a
  tier-0 row (the raw conversation the hooks save) merged into it and stayed tier 0 —
  hidden from search, then deleted by the digest; the other way round, a chunk merged into
  a memory overwrote its text. Near-duplicates merge only within tier 0 or within tier ≥ 1.
- **The MCP server could be stopped by one message** when lua-cjson isn't installed (it is
  optional): the bundled JSON parser recursed per nesting level and a deeply nested line
  overflowed the stack, out of the server's loop. It is a parse error now, and nothing a
  message raises ends the server.
- **`memo index ingest` built a map nobody read:** it wrote `codeindex:default`, while the
  brief and the `index_*` tools looked in `codeindex:<project>` — following the brief's
  "build with: memo index ingest" changed nothing, and the agent went back to grepping and
  reading files. One rule now: the project of `MEMO_SCOPE` (`repo:x` → `codeindex:x`).
- `memory_write` with `items`: a duplicate inside the batch was reported as failed
  ("merged into batch item 1", `ok: false`), so an agent sent it again; it is answered
  with the row it joined (`merged_into`).
- **One far-off time made a scope unreadable:** a backdated `created_at` past what the
  clock functions show (a nanosecond count read as seconds) was stored, and every
  `memory_search` / `memory_recent` of that scope then failed; a millisecond count gave a
  5-digit year an export couldn't read back. Times outside the years 1000–9999 are
  refused (writes, imports, facts), and a stored one no longer breaks a read.
- With the lua-cjson a distribution packages (2.1.0 — Ubuntu's `lua-cjson`) every empty
  list went out as `{}`: `"results": {}` for no results. That version can't write an
  empty array; luamemo uses its bundled JSON code with it (lua-cjson 2.1.0.6 or newer,
  as luarocks installs, is used as before).
- `memory_update` with `scope: ""` moved the memory into the empty scope, where only its
  id found it; an empty scope or kind is now no change. `memo write-many` ignored a
  line's `tier` and `created_at` (`memo write` and `memory_write` took them): the three
  read a memory's fields in one place now.
- **An edit whose text the embedder rejected as too long was lost** (`memory_update`,
  `memo update`, a dedup merge, synced directives, accepted proposals): it failed with
  `update: db error: nil`, while a write of the same text is kept without a vector. An
  update keeps it the same way now (`was_truncated`, a warning). `memo reembed` failed on
  such a memory too and left its old vector — after a change of vector size the switch
  could never finish.
- `memo export --out` onto an existing world-readable file kept its mode (now
  0600); `memo learn --rollback` now records its own audit row.
- `recall_bench --mode ci` was flaky under LuaJIT (scope iteration order) — it
  writes in a fixed order now.

### Federation (org mode)

- **One binary, three roles** (config only, never auto-detected): *solo*
  (default, unchanged — one database per project), *dev* (`memo calibrate
  --org-url URL --org-fingerprint FP`) and *org central* (`memo calibrate --role
  org --org-name NAME`). Devs talk to the central through `memo serve`, never its
  database. See README → Federation.
- **Local network / VPN only — no hosted anything.** `memo serve` binds only to
  loopback / private / Tailscale addresses and drops public peers; a dev refuses a
  central that resolves to a public IP (new `luamemo.netguard`: IPv4 + IPv6,
  CGNAT 100.64/10, ULA, link-local, every resolved address). `memo serve` is an
  event loop: a client that sends or reads slowly can't hold it up for others;
  open connections are capped (overall and per address, the longest-idle one
  closed to make room) and request bodies in flight share a memory budget.
- **No passwords or tokens: keys + a pairing code (SSH model).** The central's
  Ed25519 identity has a public fingerprint the admin hands out; each dev machine
  creates its own key (per-user keyring `~/.config/luamemo`, 0700 / 0600,
  encrypted, never leaves the machine). Pairing pins the central's key; both sides
  show the same short code derived from both public keys; the admin approves that
  code (`memo org devs pending | approve CODE | remove REF`; a code matching two
  pending requests is refused, not approved for both). Pairing is limited per
  address (IPv6: per /64) — a few pending requests and a few requests a minute,
  checked before any signature work — so one machine can't crowd the queue; a
  request claiming someone's identity from another address can't remove theirs;
  the queue is storage-bounded (the oldest pending request makes room), requests
  expire after 24 h, and `memo org devs clear-pending` drops them all. An
  approval that races with the device re-sending its request is kept.
  Nothing secret is typed, printed or transported.
- **Built-in encrypted channel (protocol 3, libsodium).** One-round handshake
  (Ed25519-signed transcripts, ephemeral X25519, HKDF-SHA256 → forward secrecy),
  then XChaCha20-Poly1305 envelopes under one key per direction, every message
  numbered (a nonce never repeats under a key; replay / reorder refused),
  DB-backed sessions (survive restarts). Unknown / pending / removed keys are
  refused before expensive crypto; each hello also carries a MAC under a key only
  that device and the central can derive (static X25519 agreement of their
  identity keys, Ed25519 → X25519), checked with one HMAC before any signature
  work — knowing a device's public key lets nobody force signature work or lock
  the device out; a replayed handshake is refused. The central's signed welcome
  names the approved identity. Peers of another protocol version refuse each
  other, saying which side to upgrade.
- **Secrets store: internal secrets + per-user stores.** Store instances
  (`secrets.open`), internal entries under the reserved `luamemo.` prefix that
  only luamemo's code can read — `secret_execute` refuses them before any request
  and listings mark them.
- **One org database per machine; project tags; switching.** The first project of
  an org records its database (and embedder) as the org's database on this
  machine; later projects join it (their `.luamemorc` gets its `MEMO_DB` and
  embedder keys), each keeping its `repo:` scope; a project with its own memories is
  offered `memo org adopt` (copies memories, reinforcements, retrieval events,
  graph facts, observations and learned weights — idempotent, re-embedded when
  the embedders differ, the source never modified). A database belongs to one
  org. A different central fingerprint = a different org: calibrate leaves the old
  one first (last push; replica, weights and sync state go with the last project
  using them); `memo calibrate --role solo` leaves too. `metadata.project` tags
  (`memo org directives --project`), and `memory_search project=…` narrows `org:`
  scopes to one project + org-wide rows (all search legs). Existing MCP entries
  get their database / embedder / org settings synced by calibrate.
- **Knowledge proposals (dev → admin → org).** Devs never push memories
  wholesale. A deterministic filter proposes a `repo:` fact / decision only when
  it's proven by use, secret-free, free of first-person preference / style
  language, grounded in the project's code index and not already in the org
  (`memo org proposals [candidates --explain | withdraw | private]`); triples mode
  only, `MEMO_ORG_PROPOSE=0` / `MEMO_ORG_PROPOSE_SCOPES` to limit. The central
  re-checks, merges the same knowledge from several devs (support), suppresses
  rejected content until it changes, and the admin decides (`memo org review
  [show | approve | approve --top N | reject | remove]`). Approved knowledge lands
  at tier 1, tagged with its project, decaying (`MEMO_ORG_KNOWLEDGE_DECAY`, 0.01/day);
  a changed source is re-proposed as an update of the same org memory.
- **No silent loss.** Use of approved knowledge (praise / direct command / miss,
  top of a pushed search, the proposer's use of its original) raises its
  importance and restarts its decay clock; decay, summarization, bulk deletes and
  digest purges never remove it, and corrections never drop it below tier 1. Only
  the admin removes it.
- **Session brief:** a dev's brief says when the device isn't paired yet or the
  last sync failed; the central's brief says what waits for the admin (pairing
  requests, proposals — the admin decides).
- **Protected core tier.** `memo org directives <path>` ingests Markdown standards
  as org directives (tier 3, never decaying; one per `#`/`##` section; idempotent
  re-sync with in-place updates and pruning — never after a skipped or unreadable
  file). Nothing else can write that tier on the central, and every `org:` scope is
  a read-only replica on a dev. Enforced on every mutation path (write / bulk /
  update / delete / dedup-merge / digest / consolidation / summarizer) through
  unforgeable in-process capabilities.
- **Dev replica + sync.** Paged, resumable, time-boxed pulls with a versioned
  manifest (rows that left the org are removed, missed versions re-fetched);
  the central's vectors are reused when both sides run the same embedder, else
  rows are re-embedded locally. Triggers: session start (`memo brief` also
  announces the replica), a stale org-scope search (`MEMO_ORG_SYNC_TTL`, 900 s),
  `memo org pull|push|sync|status`. Offline-safe: a failed pull keeps the replica.
- **Feedback push.** Reinforcements on org memories, plus (default
  `MEMO_ORG_SHARE=triples`) their retrieval triples, attributed to the identity
  bound to the paired key (never to what a push claims) and idempotent on the
  central. `signals` mode never sends query text, event notes or proposals, not
  even after switching back.
- **Central learning.** `memo org aggregate` digests the org scope and runs the
  promotion harness over all devs' feedback with a **directives gate** (a
  candidate reranker may not push any directive out of the top results the
  incumbent keeps it in); devs pull promoted weights on their next sync.
  `promote.run` gained pluggable `gates`.
- **Serving.** `memo serve` (pure-Lua luasocket HTTP; bounded reads, strict
  Content-Length, binary bodies, request log without query strings) is the one
  federation endpoint — `GET /key`, `POST /pair`, `POST /hello`, `POST /call`
  (encrypted RPC: info / snapshot / feedback / proposals). Protocol 3.
- **Fix (affects solo too): `store.update` corrupted a "?" inside metadata or
  tags** (`{"q": "why?"}` had its "?" replaced by a parameter). Every value is
  bound as a parameter now.
- **Fix (affects solo too): almost every memory was "core" (tier 3).** Tiers were
  derived from importance with 0–1 thresholds (0.3 / 0.6 / 0.85) although
  importance runs 0–10 with a default of 1.0, so a normal write landed in tier 3:
  digest's promotion (1 → 2 → 3) had nothing left to do, and the federation
  proposal filter's "tier 2 = proven by use" held for nearly everything. Writes
  now derive `< 0.3` → 0 · `< 5` → 1 · `< 9` → 2 · `≥ 9` → 3; a write with the
  directive capability is always tier 3; digest keeps its own 0–1 relevance scale
  for escalation / reversal (a miss never demotes, a reversal never raises).
  Imported memories land in the tier their importance gives them; learned
  reranker weights should be retrained (`memo learn`) since the tier feature now
  varies.
- **Fix (affects solo too): documented `memo` flags were silently ignored.**
  `memo write` / `update` / `search` / `recent` passed multi-word flags on with
  their hyphens (`--decay-rate` never reached `decay_rate`), `memo search`
  dropped `--since`, `--until`, `--tier-min`, `--tier-max` and `--ignore-decay`,
  and `memo update` dropped `--scope`. All are honoured now.
- **Docs: the MCP server's "HTTP mode" is gone from the docs** — it was removed
  from the server in 0.2.5 (`MEMO_URL` / `MEMO_TOKEN` do nothing); the CLI and
  the MCP server always use the database directly. The MCP README lists every
  tool.
- **Hardening (affects solo too): `secret_execute`'s SSRF guard** now blocks
  Tailscale / CGNAT (100.64/10) and IPv6 private ranges and checks every resolved
  address, not just the first. It also closes these bypasses: a `user@` part
  (`http://8.8.8.8:80@127.0.0.1/` was checked as 8.8.8.8 but went to loopback —
  such URLs are now refused), leading-zero IPv4 (`0177.0.0.1` is 127.0.0.1 to the
  resolver), IPv6 forms embedding a private IPv4 (`::127.0.0.1`, NAT64, 6to4),
  site-local `fec0::/10`, DNS rebinding for `http://` (the request connects to
  the address that was checked), and **redirects** (a public server answering
  302 → `http://127.0.0.1/…` had the request, `Authorization` header included,
  followed to the internal host and its answer returned — now no redirect is
  followed and a 3xx is reported). A failed request's error no longer quotes the
  URL with the secret substituted in.
- **Security fix (affects solo too): HTTPS was never verified.** luasec's
  `ssl.https` checks nothing by default (and never the host name), so anyone able
  to intercept traffic could read an `https://` `secret_execute` request or an
  embedder / reranker / summarizer API key. Every https server is now verified —
  certificate chain against the system CAs (`SSL_CERT_FILE` / `SSL_CERT_DIR`, else
  the OS bundle) plus the new **`MEMO_CA_FILE`** (a self-hosted server's CA or
  self-signed certificate, trusted in addition), and the certificate against the
  URL's host. No CA found → https refuses with a message naming what to set. No
  switch turns verification off. `luamemo.http` no longer follows redirects for
  any caller.
- **Hardening (affects solo too): `.luamemorc` and the CLI.** A value with a
  newline is refused; inside a git work tree `memo calibrate` adds `.luamemorc` to
  `.gitignore` (or says how to untrack it); a `.luamemorc` memo writes to is made
  0600 (appending to a hand-made 0644 file kept it world-readable). Command-line
  arguments reach the Lua side hex-encoded in the environment instead of spliced
  into Lua source, so a crafted argument is always data. (Settings files are now
  parsed as data — see *The Lua API is internal* above.)
- **Fix (affects solo too): training / gating / tuning searches logged
  themselves as retrieval feedback.** `memo learn` re-ran every harvested query
  through `store.search`, which appended it to `lm_retrieval_feedback` — the
  table grew on every run and learning fed on its own probes. Internal searches
  now pass `skip_feedback`.
- `cli/memo` runs Lua subcommands with `exec`, so a SIGTERM to `memo serve`
  reaches the server.

### Removed — Lapis / OpenResty and the Lua capture helpers

luamemo is used through the `memo` CLI and the MCP server; nothing in either
(nor in the agent hooks or `memo serve`) used these, so they are gone:

- the Lapis HTTP routes (`luamemo.routes`, `memory.routes.register`) and the
  `auth_fn` / `before_request` settings that guarded them;
- every OpenResty path: the `resty.http` transport (HTTP now always goes through
  luasocket + luasec, always verified), the `ngx.timer` summarizer
  (`start_background_jobs`), the `ngx.shared` vault lock and the `ngx.log` calls;
- `luamemo.hooks` and `HOOKS.md` (Lua auto-capture helpers — `memo write` /
  `memory_write` take the same kind, tags, metadata and dedup strategy);
- the `dev/` Docker Lapis app and `examples/lapis_app.lua`.

What the routes and helpers did is recorded in
`eval/fixtures/golden_routes_hooks.json`; every one of those capabilities is
reachable through `memo` and the MCP server.

Side effects: a misconfigured vault (bad master key, failed `chmod 600`) is now
reported on stderr instead of only to nginx's log, and `corpus_health_check =
true` writes its warnings to stderr at startup.

### Fixes & compatibility

- **Fix: `eval/recall_bench.lua` could not build its corpus** — it ran the
  long-gone `eval/_make_synthetic.lua`; it now runs `eval/helpers.lua` with its
  own interpreter.
- **The luamemo agent no longer pins a model.** `agents/luamemo.agent.md` named
  `Claude Sonnet 4.6 (copilot)` in its `model:` line, so VS Code switched to
  that model whenever the agent was picked. The line is gone: the agent now
  runs on whatever model you have selected.
- **New: `MEMO_PROJECT=DIR`** — the project whose `.luamemorc` `memo` reads and
  writes (and that `memo org link|adopt|leave` act on). Unset or empty: the
  current directory, as before.
- **Fix: `memo calibrate` persisted a garbage `MEMO_EMBEDDER_ADAPTER`** (e.g.
  `8000`) when the probe recommended an embedder with no adapter/url/model —
  i.e. the default `gguf_ffi` recommendation. The probe fields were joined
  with tabs and split with `IFS=$'\t'`; tab is IFS whitespace, so `read`
  collapsed the run of empty fields and every later value shifted left
  (`embed_max_chars` landed in the adapter slot). Fields are now joined and
  split on `\037` (ASCII unit separator), which never collapses; verified
  under awk, mawk and gawk with both a sparse (gguf) and a full (ollama)
  probe snippet.
- **Fix: codebase-index exclude patterns matched as character subsequences,
  silently dropping real files from the map.** `walker._glob_match` parked
  `**` on a `"\0"` sentinel, but a Lua 5.1 pattern ends at an embedded NUL,
  so `gsub("\0", ".*")` matched the empty pattern and inserted `.*` between
  every character — even the built-in `.git` default then excluded any path
  containing g…i…t in order (e.g. `luamemo/sensing/init.lua` and
  `sensing/heuristics.lua` were missing from every `memo index ingest`). The
  sentinel is now `"\1"`. Regression test added to `test_index_parse.lua`
  (fails on the old walker, passes on the fix); index + brief suites 233/0
  under both lua5.1 and LuaJIT. Re-run `memo index ingest` to pick up the
  files earlier ingests skipped.
- **Security: the codebase map could store credentials.** File rows keep each
  file's first line and the map is served to agents (`index_search`), but the
  walker indexed `.env`, `.luamemorc` (0.4 wrote the database URL on its first
  line), key files, etc. — reproduced on a fresh project: the DB password
  and an API key landed in agent-retrievable rows. Now:
  - credential files are **always** skipped, whatever the flags: `.env` /
    `.env.*` (templates `.env.example|sample|template|dist` kept), `.envrc`,
    `.luamemorc`, `.memorc`, `.pgpass`, `.netrc`, `.npmrc`, `.pypirc`,
    `.htpasswd`, `.git-credentials`, `.dockercfg`, `*.pem|key|p12|pfx|jks|keystore`,
    SSH private keys, `lm_master_key*`, and anything under `.ssh/`, `.aws/`,
    `.gnupg/` (`walker.is_secret`);
  - inside a git work tree, gitignored files are skipped (tracked files and
    submodule contents kept; a root that is itself gitignored is walked
    unfiltered); opt out with `memo index … --no-gitignore` /
    `respect_gitignore = false`;
  - `memo index ingest|update --exclude` now **adds** to the defaults
    (`.git`, `vendor/`, `node_modules/`) instead of replacing them — before,
    `--exclude dist/` silently re-included `.git/` internals.
  An existing map is purged of such files by the next `memo index update`.
  New `eval/tests/test_index_walker.lua` (67 checks, 35 of them fail on the
  old walker).
- **Fix: `memo calibrate` persisted `gguf_ffi` on any LuaJIT + C-toolchain host
  even when the shim wasn't built / no model was downloaded** — every
  write/search then failed until the user finished a manual setup. The gguf
  embedder is now picked only when `probe.gguf_ready()` passes (shim built,
  model found via `MEMO_GGUF_MODEL` or `~/models/`, and one real embedding
  succeeds under `luajit`); calibrate then persists `MEMO_GGUF_MODEL` and the
  model's native dim. A capable-but-not-set-up host gets a working embedder
  (service ladder, else an interim `hash` at 768 dims, the GGUF model's size) plus
  the setup guide as an optional upgrade, with the switch steps (`memo config set`,
  `memo reembed --all`).
- **Fix: calibrate's own codebase scan never used the embedder it had just
  chosen.** Later phases kept the environment from before the probe, so on a
  fresh install the scan embedded with the 384-dim `hash` default while the
  chosen embedder was 768-dim (`expected 768 dimensions, not 384`, 0 memories
  written), `gguf_ffi` ran under lua5.1 (no FFI), and the generated MCP env
  lacked the model path / `MEMO_EMBED_DIM`. calibrate now re-reads
  `.luamemorc` after persisting (and re-picks the interpreter).
- **Fix: calibrate reported "0 errors" when writes failed** — `write-many`
  printed only successes to stdout; failures now stream as `{ok=false,error}`.
- **Fix: `memo calibrate --no-gguf` was rejected** ("unknown arg") by the shell
  wrapper although the probe supports it and its own guide recommends it.
- **Fix: calibrate's Ollama / TEI recommendations could not embed.** The
  service ladder chose by hardware (GPU/Docker/RAM) without checking anything
  was running (Ollama was recommended even when unreachable), persisted
  container-only hostnames (`host.docker.internal:11434`, `lapis-tei-embed:80`)
  into `.luamemorc` and the MCP env although the CLI and MCP server run on the
  host, and omitted the endpoint path the adapters POST to (`/api/embeddings`,
  `/embed`). Now a service is chosen only if it answers a real embedding through
  the luamemo adapter (`probe.ollama_ready`, `probe.tei_ready` — running TEI
  containers are found via `docker ps`, model from `/info`); the tested host
  endpoint and live dim are persisted, and the in-container URL is printed as a
  comment in the app snippet. When nothing answers, calibrate prints what to
  start (`ollama pull …`, a `docker run` line for TEI bge-m3) and — with no gguf
  interim available — exits with the options instead of persisting a dead URL.
- **Fix: `luamemo.http` returned status `1` for every plain-Lua (luasocket)
  request.** The table form of `socket.http.request` returns
  `(1, code, headers, status)`; the success flag was read as the HTTP status,
  so `util.check_http` never saw a 404/500 — embedders, rerankers and
  summarizers parsed error bodies as data (e.g. a missing Ollama model surfaced
  as "response missing 'embedding'" instead of the 404), and transport errors
  lost their message. New `eval/tests/test_http.lua` (throwaway local server;
  7 of 10 checks fail on the old code).
- **New: `MEMO_LUA`** — the LuaJIT interpreter `memo` runs (a name or a path).
- **Fix: the codebase-index walker crashed whenever luafilesystem was
  installed** (any Lua version): it dropped the directory object `lfs.dir`
  returns, which luafilesystem ≥ 1.8 requires ("directory metatable expected,
  got nil"). New lfs-vs-`find` parity test so both walker backends stay covered.

### Development (eval harness / test suite — no effect on the installed tool)

- **Committed test runner: `luajit eval/tests/run.lua`** (see `eval/README.md`). It runs every
  `eval/tests/test_*.lua` in a clean environment — a fresh SQLite database per file,
  a temporary `HOME`, no inherited `MEMO_*` — prints one line per file and exits 1 on any
  failure. It also fixes a test-isolation bug: tests that run `./cli/memo` from the
  repository root picked up the checkout's own `.luamemorc`, so they wrote to the developer's
  database instead of the one they passed; and the ConvoMem / LoCoMo smoke tests defaulted to
  a shared benchmark database.
- The ConvoMem / LoCoMo / MemBench smoke tests read their fixtures from the
  gitignored `eval/data/`, so they failed on a fresh clone. Fixtures now live in
  the tracked `eval/fixtures/` (`convomem_tiny.json`, `locomo_tiny.json`,
  `membench_tiny/`); smoke outputs go to a temp file instead of `eval/results/`,
  and the runners are launched with the test's own interpreter (LuaJIT runs now
  exercise them under LuaJIT).
- `test_membench.lua` was rewritten for the current loader (the old one called
  the removed `iter_questions` / `iter_sessions`); `membench_tiny/` uses the real
  per-category layout and the test runs the real `membench_run.lua` on it.
- `membench.load` iterated topic keys with `pairs()`, so question ids — and which
  questions a `--n` subset picks — differed between lua5.1 and LuaJIT; keys are
  now sorted. New `membench_run.lua --scope-prefix P` (default `mb`) so tests
  never wipe real `mb:<embedder>:*` benchmark scopes. Integral MemBench ids are
  formatted as integers (Lua 5.3+ decoded them as `"1.0"`).

## [0.4.1] — hotfix (7 issues from 0.4.0-1 beta testing)

A focused patch fixing everything found during real-world upgrade testing of
0.4.0-1 (upgrading an existing project, switching to the in-process `gguf_ffi`
embedder). All seven issues confirmed and fixed with an isolated repro for each.

- **Fix: `memo calibrate` died silently (exit 1, no error) whenever stdin
  wasn't a terminal** — e.g. run from a script, CI, or an AI agent's shell
  tool. Root cause: several `read` prompts in the MCP-config and
  schema-apply phases had no TTY guard; under `set -e`, a `read` that hits
  EOF kills the script instantly with no message. All prompts now detect a
  non-interactive shell and skip with a visible note instead of dying.
- **Fix: the published rock omitted `gguf_shim.c` / `build.sh`**, so the
  in-process embedder could not be built from a stock `luarocks install` —
  the flagship 0.4.0 feature was unusable out of the box. Both files now
  ship via `copy_directories`; `build.sh` also no longer assumes its own
  directory is the Lua module path (it isn't, under LuaRocks' packaging
  layout) — it now asks the Lua interpreter's own module resolution where
  `ffi_shim.lua` actually lives and builds the shim there, verified
  end-to-end against a real local `luarocks install`.
- **Fix: `memo ping --embedder` never checked local embedders** (`hash`,
  `gguf_ffi`, …) — it only probed `MEMO_EMBEDDER_URL` and unconditionally
  reported `[SKIP]` otherwise, even when a local embedder was badly
  misconfigured (wrong model path, unbuilt native shim, wrong architecture).
  Now calls the embedder module's own `selftest()`.
- **Fix: `MEMO_EMBED_MAX_CHARS` was silently ignored by every CLI write /
  search call** — `cli/_common.lua`'s environment bootstrap never read it
  into `cfg.embed_max_chars`, so the truncation safety knob `memo calibrate`
  recommends and persists had no effect where it mattered (`memo doctor`
  reported it as `unset` even when configured).
- **Fix: `memo doctor` was the only subcommand that required `--setup PATH`**
  — it now bootstraps from the environment (`MEMO_DB_URL`/`MEMO_EMBEDDER`/
  `.luamemorc`) exactly like `write`/`search`/etc. already do; `--setup` is
  still available for a custom `setup()` call.
- **Fix: the MCP server reported a stale hardcoded version** (`"0.3.1"`,
  predating several releases) in both `initialize`'s `serverInfo.version`
  and the `memory_status` tool. Added `luamemo.VERSION` as the single source
  of truth; both now report it correctly (the `memory_status` field was
  actually always `"unknown"` before this, since the field it read never
  existed — a second bug the version-string report incidentally surfaced).
- **New: `memo reembed --scope SCOPE [--batch N] [--dry-run]`** — re-embeds
  every memory in a scope with the currently configured embedder.
  Switching embedders (including `memo calibrate` re-picking a different
  "best fit" on a new host) leaves existing rows with a different, never-
  comparable vector space **even at the same `embed_dim`**, silently
  degrading vector-search relevance with no error (FTS still partially
  covers for it, which is exactly why this is easy to miss). Verified
  end-to-end: a query's top-hit `vec_score` went from ~0.10 (noise floor)
  to 0.79 (correctly ranked) after `reembed`.
- **New: `memo calibrate` now warns when the embedder is about to change**
  and the target scope already has existing memories — both when switching
  away from a locally-known prior embedder, and (softer wording) when a
  fresh `.luamemorc` connects to a database that already has rows from
  elsewhere. Points at `memo reembed`.

### Also fixed while verifying the above
- `eval/tests/test_index_parse.lua`: the store.lua spot-check matched any
  file ending in `store.lua`, which also caught the new (0.4.0)
  `luamemo/learner_store.lua` — a false-negative regression risk, not a
  product bug. Matched on the exact path instead.

## [0.4.0] — unreleased

Major unreleased release covering two arcs: the codebase index / agent-delivery
layer + hybrid-search rewrite (below), and the learned-from-usage / in-process
embedder / self-maintenance work described here.

### Learned-from-usage, in-process embedder, self-maintenance

A large arc that makes retrieval **learn from real usage** (opt-in, with
zero-regression guardrails), adds an **in-process semantic embedder**, and lets
memory **maintain itself** without an external trigger.

- **In-process semantic embedder (`gguf_ffi`).** Runs EmbeddingGemma directly via
  a tiny LuaJIT-FFI shim over llama.cpp (`luamemo/embedders/native/gguf_shim.c`) —
  bge-m3-class recall on CPU, no HTTP sidecar. `memo calibrate` recommends it when
  the host can build it (LuaJIT + C toolchain), persists `MEMO_EMBEDDER=gguf_ffi`,
  and launches `luajit`; `--no-gguf` opts out. Optional GPU offload via
  `MEMO_GGUF_NGL` / `MEMO_GEN_NGL` (activates when llama.cpp is built with CUDA).
  The `openai` adapter is reframed as `openai_compatible` (serves OpenAI or any
  self-hosted vLLM / LM Studio / TEI endpoint); `openai` kept as an alias.
- **Learned-from-usage retrieval.** Opt-in `feedback_enabled`: retrieval events and
  reinforcements (`lm_reinforcements`) become training triples for a pure-Lua
  **learned reranker** and **projection** (`luamemo.rerank_train` /
  `projection_train`). Corrections/outcomes label the data — raw frequency never
  does. Frozen base models; only small learned layers adapt.
- **Retrieval-miss sensor** (migration 011, `miss` event type). A "miss" = retrieval
  failed to surface a needed memory (the opposite of a content mistake): detected
  automatically from near-duplicate writes and from corrections whose target was
  never retrieved. A miss bumps the memory's importance (more findable next time)
  and trains the ranker — it never diminishes the memory.
- **Per-scope promotion harness** (migration 013; `luamemo.promote` +
  `learner_store`). `memo learn <scope>` harvests feedback → trains → evaluates on a
  **held-out gate** → promotes the new weights only if they beat the incumbent, else
  rejects; weights are versioned per-scope in the DB with rollback + an audit log
  (`lm_promotion_runs`). The reranker loads a scope's own promoted weights at search
  time.
- **Signal capture.** `memory_sense` MCP tool + `memo sense` CLI relay a session's
  turns (luamemo can't read chat) into reinforcements — explicit-pattern heuristics
  always, plus an optional in-process instruct model (`MEMO_GEN_MODEL`, gemma-3) for
  implicit signals (experimental, precision-first). Idempotent.
- **Self-maintaining digest** (migration 012, `lm_digest_state`). A debounced
  auto-digest piggybacks on writes (`auto_digest_enabled`, enabled by `memo
  calibrate`) so tier promotion / consolidation / decay run without an agent or
  scheduler calling `memo digest`. Race-safe (atomic per-scope claim).
- **Hierarchical multi-scope search.** `store.search{ scopes = {…} }` (and MCP
  `memory_search.scopes`) searches a set of scopes as one union; higher-tier
  memories (e.g. org directives) surface first via the existing weight.
  `store.resolve_scopes{org,repo,user,global}` composes the effective set.
- **Fix:** `memo`'s interpreter selection now prefers LuaJIT when
  `MEMO_EMBEDDER=gguf_ffi`, so every embedder-backed CLI command works under the
  in-process embedder (previously failed under PUC lua5.1's missing FFI).
- Env bridge for the opt-in switches (`MEMO_FEEDBACK_ENABLED`, `MEMO_AUTO_DIGEST`,
  `MEMO_AUTO_DIGEST_INTERVAL`, `MEMO_MISS_THRESHOLD`), shared by the api/CLI and MCP.

### Codebase index, agent delivery & hybrid-search rewrite

A whole-repository **codebase index** plus an **agent-delivery layer** (MCP tools
+ auto-injected session digest), and a **hybrid-search rewrite** that improves
lexical recall for all searches.

- **Codebase index (`luamemo.index` / `memo index`).** Indexes a repository into
  queryable memory rows under `codeindex:<project>` scopes:
  - `kind="file"` (one per tracked file), `kind="symbol"` (functions/classes/
    methods), `kind="dependency"` (import/require edges), `kind="diff"` (git-diff
    hunks). Symbols carry `path`, `line`, `symbol_type`, `exported`, `arity`, etc.
  - **Whole-repo by default** — every text file (any language, plus extensionless
    files) gets a `file` row; symbols are extracted where a parser exists.
  - **Multi-language symbols**: pure-Lua pattern parsers for Lua, Python and
    JavaScript/TypeScript, dispatched by extension. **universal-ctags** enrichment
    covers any other language when the `ctags` binary is present, with graceful
    fallback to file-only when it is absent.
  - **Incremental** `update` via per-file checksums (unchanged files skipped;
    deleted files removed). File-level delete-before-write makes ingest idempotent
    and crash-safe.
  - **Dependency graph** mirrored into the knowledge graph (`requires` /
    `required_by`), powering one-hop blast-radius traversal: `index.explore`.
  - **Diff ingestion**: `memo index diff --commit SHA | --file FILE | --stdin`
    parses unified diffs into searchable `diff` rows with symbol attribution.
  - CLI: `memo index ingest|update|search|explore|status|invalidate|diff` with
    `--extensions csv|*`, `--no-symbols`, `--embed-file-rows`, `--exclude`.

- **MCP server: 21 tools (was 17).** Four new codebase-map tools return compact,
  token-lean text (path:line — name (type) — doc), not full JSON:
  `index_search`, `index_outline` (list a file's symbols before editing),
  `index_explore` (callers/callees), `index_status`. The server now **self-locates
  its bundled modules from its own script path** — no `LUA_PATH` needed, and a
  stale system install can't shadow the bundled code.

- **Session digest (`memo brief`) + SessionStart hook.** A tiny, fail-soft,
  timeout-capped summary (memory count + latest titles + codebase-map size + tool
  hints) meant to be auto-injected at session start so an agent knows what
  persistent context exists without being asked. The plugin `hooks/hooks.json`
  emits it as `hookSpecificOutput.additionalContext` (verified injecting into a
  live Claude Code session).

- **Hybrid-search rewrite (affects all `store.search`).** The pgvector candidate
  pool is now the **union of the vector-nearest rows and the top FTS matches**
  (previously vector-nearest only, then re-ranked). Lexical/FTS-only hits are now
  found regardless of vector distance — including rows stored without an embedding.
  `COALESCE`-guards keep NULL-embedding rows from corrupting rank order.

- **Embed-cost control.** `store.write_many` accepts a per-row `no_embed` flag →
  the row is inserted with a `NULL` embedding (no embed call), surfaced via the
  FTS leg. The codebase index stores `file` rows FTS-only by default; their body
  is enriched with split path words + a `defines: <symbol names>` digest so
  path/multi-word lexical queries match. Opt back in with `--embed-file-rows`.

- **Store additions**: `store.search({ metadata_filter = {…} })` (JSONB WHERE
  predicates) and `store.delete_where({ scope, kind, metadata_filter })` (bulk
  delete without an embed call). Skill + agent docs updated with the codebase-map
  workflow.

- **Recall benchmarks — re-run, no regression.** Per the pre-commit checklist
  (`store.lua` changed), the LongMemEval / LoCoMo / ConvoMem hash/bruteforce
  benchmarks were re-run (`*_hash_v040.json`; version sections added to
  `eval/results/{longmemeval,locomo,convomem}.md`):

  | benchmark (hash, bruteforce) | R@1 | R@10 | MRR | vs v0.3.2 |
  |------------------------------|----:|-----:|----:|-----------|
  | LongMemEval (n=500) | 54.0% | 83.4% | 0.630 | identical |
  | LoCoMo              | 45.2% | 82.5% | 0.565 | identical |
  | ConvoMem            | 82.5% | 96.5% | 0.890 | R@1 −0.1pp (≈1 q of 2,478; noise) |

  The candidate-union rewrite is on the **pgvector** path; the brute-force path
  (which these runs use, for continuity with the historical baseline) is
  unchanged — so the table above is the regression guard.

- **pgvector path validated (new).** Two follow-up sweeps confirm the pgvector
  backend is sound and the hybrid rewrite is safe:

  1. *Hybrid-union A/B (hash, pgvector).* Union candidate pool vs the old
     vector-nearest-only pool: **≤0.1pp on all three benchmarks** (LME/LoCoMo/
     ConvoMem identical to within 1 question). On prose NL-QA the vector-nearest
     pool already contains the top-FTS rows, so the union is a no-op there; its
     value is the FTS-only / lexically-distant case (the code index, `no_embed`
     rows) which these prose sets don't exercise.

  2. *pgvector-vs-bruteforce at real embedders* (bge-m3 1024-dim via TEI, and
     ollama `nomic-embed-text` 768-dim), each backend pair sharing identical
     embedder config so only storage/search differs:

     | benchmark | embedder | pgvector R@1 / MRR | bruteforce R@1 / MRR | Δ R@1 |
     |-----------|----------|-------------------:|---------------------:|------:|
     | LoCoMo    | bge-m3   | 58.3% / 0.698 | 58.4% / 0.698 | −0.1pp |
     | LoCoMo    | nomic    | 52.9% / 0.639 | 52.8% / 0.638 | +0.1pp |
     | ConvoMem  | bge-m3   | 91.7% / 0.940 | 92.1% / 0.942 | −0.4pp |
     | ConvoMem  | nomic    | 90.2% / 0.931 | 90.2% / 0.931 | −0.0pp |
     | LME       | bge-m3   | 100% / 1.000  | 100% / 1.000  |  0.0pp |
     | LME       | nomic    | 99.8% / 0.998 | 99.8% / 0.998 |  0.0pp |

     **HNSW approximate search matches exact cosine to ≤0.4pp R@1 / 0.002 MRR**
     across 768- and 1024-dim — the pgvector backend costs essentially no recall.
     Full results in `eval/results/{longmemeval,locomo,convomem}.md`.

  - *Eval-infra fix (`eval/sidecars/docker-compose.yml`).* The TEI bge-m3 sidecar
    hung the full request timeout (no error) on any single input exceeding
    `MAX_BATCH_TOKENS`; ~30% of LME oracle sessions exceed the old 4096 default.
    Raised to 7168 (the 6 GB RTX 2060 VRAM ceiling; 8192 OOMs), added
    `AUTO_TRUNCATE` (hang → fast 424), and capped eval bodies via
    `EMBED_MAX_CHARS` (24000 bge-m3 / 8000 nomic). bge-m3's longest ~2% of
    sessions are tail-truncated as a result.

## [0.3.6] — 2026-06-05

- **VS Code Agent Plugin (Preview).** The luamemo repo is now a valid VS Code
  agent plugin installable via **Chat: Install Plugin From Source →
  `https://github.com/kaio326/luamemo`**. Ships five files (no Lua changes,
  not part of the LuaRocks package):
  - `plugin.json` — Copilot-format manifest (skills + agents)
  - `.claude-plugin/plugin.json` — Claude-format manifest (adds MCP server)
  - `skills/session-memory/SKILL.md` — on-demand skill: load context on open,
    write decisions during work, summarise on close
  - `agents/luamemo.agent.md` — memory-focused agent with on-activation
    diagnostic flow (calls `memory_status`, auto-retries via `memory_reconnect`,
    prints exact OS-specific fix commands for all four error states)
  - `.mcp.json` — MCP server definition; uses `envFile: ${env:HOME}/.luamemorc`
    so users who ran `memo calibrate` get DB connectivity automatically

- **`memo calibrate` now installs the VS Code plugin automatically.**
  A new `_calibrate_plugin_phase` step clones the repo into the VS Code
  agentPlugins directory (`~/.config/Code/agentPlugins/github.com/kaio326/luamemo`
  on Linux; `~/Library/Application Support/Code/agentPlugins/...` on macOS).
  On subsequent runs it runs `git pull --ff-only` to keep the plugin current.
  Skips silently if `git` is not on PATH or VS Code is not installed.
  Pass `--no-plugin` to opt out.

- **`memo calibrate --help` / `-h` flag.** Prints a concise reference of all
  supported flags and exits 0. Previously there was no discoverable flag
  reference without reading the source or README.

## 0.3.6 — 2026-05-31

- **Bug fix — `memo ping --embedder` crashed when `MEMO_EMBED_DIM` was not set.**
  `ping.lua`'s `check_embedder()` called `embed.configure()` without `embed_dim`.
  Inside `embed.lua`, the dimension-mismatch guard ran unconditionally: when
  `cfg.embed_dim` is nil, `#vec ~= nil` evaluates to `true` and the branch falls
  through to `string.format("%d", nil)`, raising a hard Lua error.  The embedding
  itself had already succeeded.  Fix: guard the check with
  `cfg.embed_dim and cfg.embed_dim > 0` so it only fires when a dimension
  expectation was actually configured.  Applied to both `M.embed()` and the async
  variant `M.embed_async()` in `luamemo/embed.lua`.

- **`memo ping --embedder` now reads the full embedder config from env.**
  `ping.lua` previously read only `MEMO_EMBEDDER_URL` and `MEMO_EMBEDDER_ADAPTER`,
  ignoring `MEMO_EMBED_DIM`, `MEMO_EMBEDDER_MODEL`, and `MEMO_EMBED_MAX_CHARS`.
  This made `memo ping` an unreliable proxy for whether `write`/`calibrate` would
  work.  `check_embedder()` now reads all five env vars and passes them to
  `embed.configure()`, matching the config surface used by the rest of the CLI.

- **HTTP errors now include the target URL and raw socket error.**
  `http.lua`'s `try_socket()` returned generic strings such as
  `"http: request failed (network error)"` with no indication of which URL was
  attempted or what the underlying socket error was.  All three error paths in
  `try_socket()` now append `" — <url>"` and, where available, the socket-level
  error string (e.g. `"connection refused"`, `"timeout"`).

- **`memo calibrate --keep-embedder` flag added.**
  Passing `--keep-embedder` skips the probe-and-persist step so that an existing
  working embedder config in `.luamemorc` is preserved.  Useful when re-running
  calibrate to ingest new commits on a machine where the GPU probe would recommend
  a TEI endpoint that is not running.

## 0.3.5 — 2026-05-28

- **`memo setup` subcommand.** Creates a `SETUP_CHECK` file in the project root
  with agent-readable step-by-step first-run verification instructions.  Running
  `memo calibrate` on a fully-configured project deletes `SETUP_CHECK`
  automatically.  `--root DIR` sets the target directory; `--force` overwrites an
  existing file.

- **`memo calibrate` now persists auto-derived `MEMO_DB_URL` to `.luamemorc`.**
  All four auto-derive paths (`DATABASE_URL`, `POSTGRES_*`, `PG*`, and
  docker-compose auto-detect) previously set `MEMO_DB_URL` only in the current
  shell.  After a restart the derive ran again and sometimes selected the wrong
  database.  All paths now call `_save_rc_key` immediately after deriving the URL,
  consistent with the existing manual-prompt path.

- **`memo calibrate` now persists probe-recommended embedder config to `.luamemorc`.**
  The host probe writes a Lua config snippet listing the recommended
  `embedder_adapter`, `embedder_url`, `embedder_model`, `embed_dim`, and
  `embed_max_chars`.  All five are now extracted and written to `.luamemorc`
  using **write-if-absent** semantics: written on the first run from the system
  recommendation, preserved unchanged on all subsequent runs.  This prevents
  calibrate from clobbering a working host-side `MEMO_EMBEDDER_URL` with a
  Docker-internal hostname, and from resetting `MEMO_EMBED_DIM` to 384 when the
  probe cannot reach the embedder on re-runs.

- **TEI CPU sidecar healthcheck now uses `curl` instead of `wget`.**
  `eval/sidecars/docker-compose.yml` used `wget -qO-` in both service
  healthchecks.  `wget` is not present in the TEI CPU image (`cpu-1.7`), causing
  the healthcheck to always fail.  Changed to `curl -fsS` (already used by the
  reranker stub in `tei.md`).  Also corrected the remaining `wget` reference
  inside `eval/sidecars/tei.md`'s standalone compose snippet.

- **VRAM pre-check note added to `eval/sidecars/tei.md`.**
  Added a `nvidia-smi` command before the "Pull and start" block in the bge-m3
  embed sidecar section so users know to verify free VRAM (~3 GB) before pulling
  the GPU image.

## 0.3.4 — 2026-05-26

- **Bug fix — `memo calibrate` ingest wrote 0 memories.**
  `luamemo.cli.api.dispatch()` called `read_json_stdin()` (which drains all of
  stdin via `io.read("*a")`) before invoking the `write-many` handler.  Because
  `write-many` streams NDJSON row-by-row via `io.lines()`, stdin was already
  exhausted and `json.decode()` threw "Expected the end but found T_OBJ_BEGIN"
  on the multi-object stream.  Fix: `dispatch()` skips `read_json_stdin()` and
  passes `{}` directly when the command is `write-many`.

- **Bug fix — MCP tools `memory_status` and `memory_reconnect` rejected by client.**
  Both tool `inputSchema` blocks contained `required = {}`.  Lua's empty table
  serialises as a JSON object `{}`, but JSON Schema requires the `required` field
  to be an array.  VS Code Copilot (and other strict MCP clients) rejected the
  schema with "Incorrect type. Expected 'array' at /required" and omitted both
  tools.  Fix: removed the empty `required` field from both schemas; absent
  `required` is equivalent to `required: []` per JSON Schema spec.

## 0.3.3 — 2026-05-25

- **Eval test suite — consolidated smoke tests into 7 grouped files.**
  All 21 individual `eval/tests/smoke_*.lua` files and `eval/tests/test_bug_fixes.lua`
  are merged into 7 domain-grouped test files under `eval/tests/`:
  - `test_pure.lua` — pure-Lua tests (bug fixes, recommend, paraphrase, cross-encoder)
  - `test_core.lua` — DB-backed core tests (bruteforce, write_many, tiers, promote, decay/dedup/summary)
  - `test_features.lua` — feature tests (KG, patterns, query boosts, temporal, embed probe)
  - `test_pipeline.lua` — pipeline tests (consolidate, digest, MCP tools)
  - `test_convomem.lua` — ConvoMem dataset loader + end-to-end runner smoke
  - `test_locomo.lua` — LoCoMo dataset loader + end-to-end runner smoke
  - `test_membench.lua` — MemBench dataset loader + integration mini-run
- **Eval helpers — two shared modules replace three ad-hoc scripts.**
  `eval/helpers.lua` replaces `eval/_resty_http_shim.lua` (resty.http shim for
  plain `lua5.1`) and `eval/_make_synthetic.lua` (LongMemEval synthetic-set
  generator). `eval/utils.lua` replaces `eval/paraphrase.lua` as the
  deterministic paraphrase generator; both are `require`-able from any eval harness.
  All runner files (`convomem_run.lua`, `locomo_run.lua`, `longmemeval_run.lua`,
  `membench_run.lua`, `recall_bench.lua`) updated to use the new names.

- **Bug fixes (carried from v0.3.2 working tree).**
  - `pg_array()` — backslash / double-quote / single-quote escaping to prevent
    SQL injection through user-supplied tag values.
  - SSRF dot-pattern fix in `luamemo.secrets` — `^172%.3[0-1].` corrected to
    `^172%.3[0-1]%.` so `172.30X0.0` is no longer wrongly blocked.
  - `_ts_to_epoch()` UTC offset — `os.time({UTC table}) - _tz_offset` had the
    wrong sign and doubled the error on non-UTC machines (off by 2×tz_offset).
    Corrected to `+ _tz_offset`; verified on a UTC-5 host that the result equals
    the known epoch for 2024-01-01 00:00:00 UTC (1704067200). Test updated with
    a hard correctness assertion.
  - `_probe_backend()` column-type check — queries `pg_attribute` for the actual
    `typname` instead of relying on a hard-coded string comparison.
  - `http.lua request_async` — URL parser now handles IPv6 bracket notation
    (`http://[::1]:8080/path`); previously all IPv6 embedder URLs failed to parse.
  - `cli/api.lua` + `mcp/server.lua` — `MEMO_EMBEDDER_ADAPTER` and `MEMO_EMBEDDER`
    env vars now fall back to defaults when set to an explicit empty string
    (Lua `""` is truthy, so bare `or "default"` accepted `""`).
  - `eval/helpers.lua` — `mkdir -p` now single-quote-escapes the output path
    to prevent shell injection from command-line argument.


## 0.3.2 — 2026-05-15

- **`luamemo.patterns` — new module: preference extraction + query-time boosts.**
  Scans each `store.write()` body for first-person preference/habit/sentiment
  signals ("I prefer X", "I always Y", "I hate Z") and inserts synthetic companion
  memories at `importance = 0.4` in the same scope. At query time, scores are
  boosted by `person_name_boost` (default +0.15) for capitalised tokens from the
  query that appear in a memory body, and by `quoted_phrase_boost` (default +0.40)
  for single- or double-quoted phrase matches. Both extraction and each boost can
  be independently disabled. New config keys: `patterns_enabled` (default `true`),
  `patterns_max_body_chars` (default 5 000), `person_name_boost` (0.15),
  `person_name_boost_enabled` (true), `quoted_phrase_boost` (0.40),
  `quoted_phrase_boost_enabled` (true).

- **MCP server — 4 new tools (17 total).**
  - `memory_status`: returns a DB health snapshot — total row count, per-scope
    breakdown via a single window-function query, and optional config details
    (embedder, backend, `embed_dim`) when `verbose = true`.
  - `memory_reconnect`: resets the pgmoon connection and verifies it with a row
    count. Useful after external scripts modify `lm_memories` directly.
  - `memory_diary_write`: writes a personal diary entry for a named agent into
    an isolated `diary:<agent_name>` scope. `agent_name` is validated
    (letters/digits/hyphens/underscores/dots only, max 64 chars; enforced in both
    diary tools to prevent scope injection).
  - `memory_diary_read`: reads the most recent N diary entries for an agent
    (default 10, max 50), newest first.

- **`luamemo.init` — `ensure_ready()` probe retry backoff.**
  When the embedder is unreachable at `setup()` time and `skip_embed_probe = true`
  is set, `store.write()` probes the embedder on each call. Without a backoff this
  hammered the embedder on every write when it was slow to start. A
  `_last_probe_ts` guard now limits retries to at most once per
  `ensure_ready_retry_secs` seconds (default 10). New config key:
  `ensure_ready_retry_secs` (default 10).

- **`store.lua` — LSH filter bypass (bug fix).**
  When a scope contained ≥ `lsh_rebuild_at` rows, the LSH SQL path emitted
  `WHERE id IN (...)` without appending the extra `kind`/`tier`/time filter
  clauses and without a `LIMIT` cap. Filters were silently dropped on large
  scopes. Both the filter clause and `LIMIT %d` are now correctly appended to
  the LSH path.

- **`store.lua` — pgvector CTE LIMIT now scales with `fetch_limit` (bug fix).**
  The inner pgvector CTE used a hardcoded `LIMIT 50` regardless of the caller's
  `limit` parameter. With high reranker candidate counts the CTE silently
  truncated the candidate set before reranking. The CTE now uses
  `LIMIT math.max(50, limit)` so the pool size tracks the request.

- **`store.lua` — `store.delete()` error string propagation (bug fix).**
  A single-variable capture pattern (`local res = db.delete(...); return res`)
  dropped the DB error string — callers received `nil, nil` on failure instead
  of `nil, "<error>"`. Fixed to return `db.delete(...)` directly.

- **`store.lua` — dead `_get_luamemo()` call outside guard (code quality).**
  `_get_luamemo()` was called unconditionally at the top of `M.write()` before
  the `if _has_ensure_ready then` guard, doing a module lookup on every write
  even when ensure_ready was not wired. Call moved inside the guard.

- **`mcp/server.lua` — hardcoded `lm_memories` table name (bug fix).**
  `memory_status`, `memory_reconnect`, and `memory_diary_read` all contained
  the literal string `"lm_memories"`. Each now calls `store_mod.table_name()`,
  respecting any custom table configuration.

- **`luamemo.http` — pre-load `ltn12` before `socket.http` (bug fix).**
  LuaSocket's lazy `_G` assignment for `ltn12` triggered OpenResty's
  `__newindex` guard when the module was loaded for the first time inside an
  OpenResty request context. Fixed by pre-loading `ltn12` via `pcall(require,
  "ltn12")` before `socket.http`.

- **`cli/memo` — `_MEMO_REQUIRED_COLS` as single source of truth.**
  The required-column list was duplicated across multiple `schema-check` paths.
  A single `_MEMO_REQUIRED_COLS` array and `_check_mem_columns()` helper now
  serve all paths. DB URL password is redacted in all credential error messages
  to prevent accidental exposure in logs.

- **`cli/calibrate` — GPU VRAM threshold note.**
  When a GPU is detected but free VRAM is below 2 048 MiB, the calibrate output
  now logs the exact VRAM figure and explains the CPU fallback instead of
  printing "No GPU".

- **`README.md` — `skip_embed_probe` and `store.write()` return convention.**
  Added a dedicated section for slow-starting embedder sidecars (`skip_embed_probe
  = true`) and a reference table documenting that `store.write()` never throws —
  failures always surface as `nil, err`.

## 0.3.1 — 2026-05-14

- **`luamemo.temporal` — word-boundary fix for month-name rules.**
  `rule("in (march)", ...)` previously fired inside any word containing
  `" in "` followed by a month abbreviation — e.g. `"classic gin martini?"`
  triggered `"in mar"` (March), and `"contain 2024"` triggered `"in 2024"`.
  All three `"in <month>"` rules (`january` standalone, the month-name loop,
  and the 4-digit year rule) now use the Lua frontier pattern `%f[%a]in%s+`
  to require that `"in"` starts at a word boundary. False-positive temporal
  windows no longer fire on non-temporal queries.
  Benchmark impact (LongMemEval n=500, hash embedder): +1.4pp R@10 vs v0.3.0
  on the skip-temporal ablation; final v0.3.1 result: **79.8% R@10** (vs
  75.0% in v0.3.0 with both regression causes present; vs 81.0% baseline).

- **`luamemo.http` — chunked transfer-encoding decode in `request_async`.**
  Ollama's `/api/embeddings` endpoint returns `Transfer-Encoding: chunked`
  with no `Content-Length`. The v0.3.0 `request_async` path read raw TCP bytes
  without decoding chunked framing, producing garbled JSON that failed to parse.
  The synchronous `socket.http` path (used in v0.2.x) handles chunked encoding
  transparently, which is why the bug was invisible until the async parallel
  embedding path was introduced. Fix: after reading the full response body,
  `request_async` now checks for a `Transfer-Encoding: chunked` header and
  decodes the chunked framing before returning. Impact: 100% of Ollama
  `write_many` calls silently failed in v0.3.0; all succeed in v0.3.1.

- **Benchmark runners — `skip_observations` defaults to `true`.**
  `consolidate.process()` (new in v0.3.0) runs during `store.search()` and
  merges synthesised observation rows into results via RRF. These rows lack
  `session_id` metadata, so they never match the gold in retrieval benchmarks —
  but they occupy rank slots, pushing actual session rows down. In ConvoMem's
  2–3-session scopes this degraded R@1 from ~85% to ~44%. All three benchmark
  runners (`longmemeval_run.lua`, `locomo_run.lua`, `convomem_run.lua`) now
  default to `skip_observations = true`. Pass `--with-observations` to opt in.

- **`store.search()` — slot-partitioned observation supplement (precision@1 fix).**
  The v0.3.0 observation search leg merged observation rows symmetrically with
  memory rows via RRF. Synthesised observations (distillations of multiple related
  sessions) scored higher than any single source session and landed at rank 1,
  collapsing R@1 by 13–45pp across all three eval corpora when `--summarizer-model`
  was passed. Root cause: RRF treats a rank-1 observation as equal to a rank-1
  memory, but observations are beliefs — they should never displace primary evidence.
  Fix: the observation merge is replaced with a **slot-append** — after all memory
  results are ranked (and reranked if enabled), up to `obs_max_slots` (default 3)
  observation rows are appended at the end of the result list. Observations
  supplement but never displace original evidence. New config key: `obs_max_slots`
  (default 3). Regression smoke: R@1 restored from 51.2% → 100% on 5-question
  LME sample with `llama3.1:8b` synthesis enabled.

- **`luamemo.http` — `socket.http` timeout now correctly honoured.**
  The `try_socket()` fallback path previously set the TCP timeout via a `create`
  callback (`sock:settimeout()`), which `socket.http` silently ignores — it only
  reads its own `TIMEOUT` module-level global. The fix sets and restores
  `socket.http.TIMEOUT` (in seconds) around each request, so per-call
  `opts.timeout_ms` is actually enforced. Without this fix, any embed call that
  exceeded the library default 10 s TCP-connect grace returned a generic
  network error instead of a timeout, making the request appear to fail
  immediately rather than waiting.

- **Default `embed_timeout_ms` raised from 5 000 ms to 30 000 ms.**
  The previous 5 s default was set for lightweight hash-embedder benchmarks and
  was far too low for any real HTTP embedder, especially CPU-hosted models.
  `luamemo.init` default, `luamemo.embed` fallback, and `luamemo.store` async
  deadline are all updated to 30 000 ms. Users running large models on CPU
  (e.g. bge-m3 via TEI without a GPU) should override via
  `setup({ embed_timeout_ms = 120000 })`.

## 0.3.0 — 2026-05-13

- **`luamemo.temporal` — natural-language temporal retrieval.**
  New module parses time expressions ("last month", "in June", "last spring",
  "recently", "yesterday", "last 30 days", etc.) directly from the query string
  and fires a temporal SQL leg alongside vector + FTS. All legs are fused via
  Reciprocal Rank Fusion (RRF). Zero new external dependencies.
  Migration: `luamemo/migrations/006_temporal_index.sql` (adds `created_at` index).

- **`luamemo.consolidate` — evidence-tracked observations.**
  New module clusters unprocessed memories by cosine similarity and either
  reinforces an existing observation (cheap UPDATE) or synthesises a new one via
  the configured summarizer. Observations surface as first-class results in
  `store.search()` with `type = "observation"`. Proof count, freshness trend, and
  evidence IDs are tracked per observation.
  Migration: `luamemo/migrations/007_observations.sql` (adds `lm_observations` table
  and `consolidated_at` column on `lm_memories`).

- **Memory tiers (0–3) — structural importance hierarchy.**
  New `tier SMALLINT` column on `lm_memories`. Tier is derived automatically from
  `importance` on write, or overridden explicitly. `store.search()` accepts
  `tier_min` / `tier_max` filters. MCP `memory_search` defaults to `tier_min = 1`,
  hiding ephemeral noise from AI agents by default (pass `tier_min = 0` to override).
  Migration: `luamemo/migrations/008_tiers.sql` (adds column, backfills, adds index).

- **`luamemo.digest` — hippocampus idle-triggered digest.**
  New module: idle-triggered pipeline that clusters tier-0 ephemeral memories,
  reinforces observations, escalates importance on repeated corrections, and promotes
  tiers. `record_event("reversal", ...)` immediately diminishes the target memory's
  importance and demotes its tier. `digest.run()` supports `dry_run` mode.
  Migration: `luamemo/migrations/009_reinforcements.sql` (adds `lm_reinforcements`
  table with FK→lm_memories).
  CLI: `memo digest [--scope SCOPE] [--dry-run] [--threshold F]`.
  MCP: new `memory_digest` tool.

- **Code quality — shared helpers in `util`.**
  `util.cosine`, `util.cluster`, `util.importance_to_tier`, and `util.table_exists`
  replace three independent copies of each in `store`, `consolidate`, and `digest`.
  `util.table_exists` caches results process-wide, eliminating repeated
  `information_schema.tables` queries.

- **Security — `record_event` delta clamped to `[-1.0, 1.0]`.**
  Previously an unclamped `tonumber(delta)` on a very large string (e.g. `"1e308"`)
  would produce `Infinity` in the `REAL` column. Delta is now clamped before insert.

- **Reversal handling fully wired.**
  `record_event(..., "reversal", delta, ...)` now immediately applies importance
  diminishment to the target memory and demotes its tier in the same call, in
  addition to recording the event.

## 0.2.9 — 2026-05-11

- **`memo ping` — standalone connectivity check.**
  New subcommand that tests DB connection, table existence, and embedder
  reachability independently, without requiring `luamemo.setup()`. Exits 0
  if all checks pass, 1 if any fail. Suitable for CI healthchecks.
  Flags: `--db`, `--table`, `--embedder`.

- **`memo calibrate --docker-compose FILE` — read Postgres credentials from Compose file.**
  New flag that parses a `docker-compose.yml` file to extract Postgres
  credentials (`POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, host port)
  and sets `MEMO_DB_URL` automatically, eliminating manual credential copying.

- **`memo calibrate` — block MCP config write when server path unresolvable.**
  Previously `calibrate` warned about a missing `mcp/server.lua` path but
  still wrote the broken config. Now it prompts interactively for the correct
  path, or skips the write entirely in non-interactive mode.

## 0.2.8 — 2026-05-11

- **`memo doctor` crash fix.**
  `memo doctor` crashed with `bad argument #2 to 'format' (string expected, got nil)`
  when `setup()` had not been called, because the setup-guard checked
  `lm.config.db_table` (which always has a non-nil default). The guard now
  checks `lm.store.backend()`, which returns `nil` until `store.configure()`
  completes inside `setup()`. Added `or '?'` on the backend format call as
  defence-in-depth.

- **Better error when `embedder_adapter` set without `embedder_url`.**
  Previously `setup()` emitted a generic `"either embedder_local or embedder_url
  is required"` error even when `embedder_adapter` was set (which looks like a
  complete config). The error now names the adapter and explains that
  `embedder_adapter` selects the HTTP request format while `embedder_url` is
  still required.

- **`memo calibrate` — robust MCP server path resolution.**
  The generated MCP config contained a broken server path
  (`/usr/local/bin/../mcp/server.lua`) when luamemo was installed via LuaRocks
  (the `memo` binary lands in `bin/` far from `mcp/`). Path resolution now
  tries four strategies in order: (1) relative to the script (dev/git-clone
  mode), (2) `luarocks show luamemo` install prefix, (3) `find` in common
  LuaRocks tree roots, (4) the original relative path with a visible warning.

- **`memo calibrate` — warn on empty `MEMO_DB_URL`.**
  If `MEMO_DB_URL` is unset when `calibrate` runs, the generated MCP config
  gets an empty connection string and the MCP server silently fails to connect.
  `calibrate` now warns loudly before writing the config and instructs the
  operator to set the variable or fix the field manually.

- **`memo calibrate` — Docker/containerized deployment note.**
  After writing the MCP config, `calibrate` now prints a reminder that
  `MEMO_DB_URL=postgresql://...@127.0.0.1:...` is wrong inside Docker — the
  MCP client runs on the host, not in the container, and should use the
  Compose service name (e.g. `@db:5432`).

- **README — Docker / containerized setup section (§3c).**
  New section documents `pg_host` and `MEMO_DB_URL` for Docker deployments,
  including a worked example reading credentials from the Lapis config object.
  Also documents the WSL2 GPU flags required to avoid OOM crashes with TEI
  (`--dtype float16`, `--max-batch-tokens 2048`, `CUDA_DEVICE_ORDER`).



- **`lua-cjson` is now an optional dependency.**
  `luamemo.json` (new module) is a portable JSON shim: it tries `cjson.safe`
  first (always present in OpenResty / LuaJIT environments, zero overhead),
  then falls back to the bundled `luamemo.vendor.dkjson` (dkjson 2.5,
  pure Lua, MIT). This means `luarocks install luamemo` now succeeds on
  minimal Alpine images and CI runners that lack a C compiler. All library
  modules now `require("luamemo.json")` instead of `require("cjson.safe")`.

- **Bundled `luamemo/vendor/dkjson.lua`.**
  Verbatim copy of dkjson 2.5 (David Kolf, MIT). Used only when `cjson.safe`
  is not available. No modifications — SHA-256:
  `9d3e5c82dcd572a6a4b764d705f72b948094124b0e338cec0d6dfefea59693b7`.

- **`luamemo/json.lua` shim.**
  `pcall(require, "cjson.safe")` + type-table guard to detect a live module
  (Lua 5.1's `require` returns `true` for nil-returning loaders, so a simple
  truthy check is insufficient). `decode()` wraps dkjson's three-return-value
  signature into the `nil, err` contract used throughout the library.

## 0.2.6 — 2026-05-09

- **`memo calibrate` auto-bootstrap — Phase 2.5 (schema check + apply).**
  `calibrate` now calls the new `schema-check` API command (which queries
  `information_schema.columns`) to verify that both `lm_memories` and
  `lm_kg_facts` are present with all expected columns. If incomplete, it
  shows what is missing, checks for `psql`, prompts `Apply schema now? [y/N]`,
  and runs `cmd_migrate | psql` automatically. New flag: `--no-migrate` skips
  this phase.

- **`memo calibrate` IDE/MCP detection — Phase 5.**
  After codebase ingest, `calibrate` now detects `.vscode/`, `~/.cursor/`,
  and the Claude Desktop config path (platform-aware). For each detected IDE
  it offers to write or update the MCP config file with a pre-built
  `luamemo` server entry (direct DB mode via `MEMO_DB_URL`). New helper:
  `_calibrate_mcp_phase()`. New flag: `--no-mcp` skips this phase.

- **`luamemo.cli.api` — `schema-check` command.**
  New handler queries `information_schema.columns` for `lm_memories` and
  `lm_kg_facts`, returns `{ ok, tables: { <tbl>: { present, missing_cols } } }`.
  Used internally by `calibrate` Phase 2.5.

- **MCP server — proactive secrets security guidance.**
  `secret_store` tool description now includes an explicit WARNING against
  asking users to paste credentials in chat, and instructs the agent to
  recommend the `memo secret-store NAME` terminal workflow instead.
  `secret_list` description similarly guides agents to suggest the terminal
  workflow when a user needs to store a new key.
  `session_start` prompt text now includes a "Security guidance — secrets"
  section so agents carry this behaviour from the very start of every session:
  never ask for credentials in chat; always redirect to the terminal command;
  proactively raise the topic when API keys or tokens are discussed.

- **Documentation — transport modes and access paths.**
  `mcp/README.md`: opening two-mode decision table (Direct DB vs HTTP API),
  "most users want direct DB" recommendation, split env-var table, new
  Transport modes section.
  `README.md`: access-path decision table before the setup steps; callout
  for Copilot/Cursor/Claude Desktop users; `--no-migrate`/`--no-mcp` flags
  documented; `memo secret-store` example corrected to use
  `MEMO_DB_URL`/`MEMO_MASTER_KEY`/`MEMO_SECRETS_FILE` (was showing HTTP
  transport vars by mistake).

## 0.2.5 — 2026-05-09

- **LSH ANN backend (`luamemo/lsh.lua`) — new module.**
  Random-hyperplane Locality-Sensitive Hashing (Charikar 2002) for cosine
  similarity. Pure Lua 5.1, zero new dependencies. Activates automatically
  on the bruteforce backend when a scope's corpus exceeds `lsh_rebuild_at`
  rows (default 10 000). Reduces the candidate fetch from 1 000 rows to
  ≈100–300, cutting search latency proportionally. Tunable via
  `lsh_enabled`, `lsh_rebuild_at`, `lsh_tables` (default 8),
  `lsh_bits` (default 12). `_get_lsh()` hooks into `_find_near_duplicate()`
  and `_search_bruteforce()`; insert/update paths keep the in-process index
  current without a full rebuild.

- **Batch dedup for `write_many()` — O(1) DB queries instead of O(N).**
  Previously each row in a `write_many()` call with `dedup_strategy != "append"`
  issued one `_find_near_duplicate()` DB round-trip.  Now: (1) an intra-batch
  dedup pass compares all pairs in the embed queue using the in-process
  `_cosine()` function; (2) one `SELECT ... LIMIT <dedup_candidate_limit>`
  per distinct scope fetches all candidates; (3) cosine matching runs in Lua
  memory.  New config key: `dedup_candidate_limit` (default 1 000).

- **Parallel async embedding for `write_many()` (`luamemo/async.lua`) — new
  module.** When running outside OpenResty and the batch has more than one
  row, embeddings are fetched concurrently via `luamemo.async.run_all()` —
  a pure-Lua coroutine scheduler built on non-blocking `socket.tcp()`.
  `luamemo.http.request_async()` and `luamemo.embed.embed_async()` are the
  public async entry-points.  Falls back to sequential embedding when
  inside OpenResty (resty.http is already non-blocking) or when using HTTPS
  or a local embedder.

- **`tune_weights` sampling fix.** For corpora > 10 000 rows,
  `_sample_rows()` now issues `TABLESAMPLE BERNOULLI` with 3× oversampling
  instead of a full-table `ORDER BY random()` scan, capping I/O while
  keeping the sample representative.

- **`migrations/005_composite_indexes.sql` — new migration.**
  Adds `CREATE INDEX IF NOT EXISTS lm_memories_scope_kind_idx ON lm_memories (scope, kind)`
  to accelerate scope+kind filtered queries on the bruteforce backend.

- **Shared helper modules (code quality).**
  `luamemo/rerankers/_common.lua` (`build_candidates`) and
  `luamemo/summarizers/_common.lua` (`build_memory_lines`) extracted from
  the Ollama/OpenAI adapters to eliminate duplication.  All callers updated.

- **`util.shell_quote`, `util.require_str` — new helpers.**
  `shell_quote(s)` wraps a value in POSIX single-quotes with `'` → `'\''`
  escaping, replacing all ad-hoc quoting in `calibrate.lua` and `secrets.lua`.
  `require_str(v, name)` validates a non-empty string argument, returning
  `nil, err` on failure.

- **Security hardening.**
  - `secrets.execute_with_secret`: SSRF guard extended with a live DNS
    re-validation pass (`socket.dns.toip`) after the hostname string-match
    check to catch bypasses via numeric-looking hostnames; multipart symlink
    guard uses `util.shell_quote`; `os.execute` exit-code check corrected for
    Lua 5.1 semantics.
  - `routes.lua`: all boolean query-param coercions delegated to
    `util.to_bool()`; `recent` limit capped at 100 (was unbounded).
  - `kg.lua`: `require_str` replaces the local duplicate validation function.
  - `hooks.lua`: `clip` alias corrected (was `trim`, which shadowed the wrong
    function), fixing silent body truncation in all 5 hook call sites.

## 0.2.5 — 2026-05-08

- **Direct DB access — HTTP layer removed.** `MEMO_DB_URL` (PostgreSQL URL)
  replaces `MEMO_URL` + `MEMO_TOKEN` for all CLI and MCP operations.
  Accepts `postgresql://[user[:pass]@][host][:port][/db]`; falls back to
  individual `PGHOST`/`PGPORT`/`PGDATABASE`/`PGUSER`/`PGPASSWORD` env vars
  or `luamemo.config` `pg_*` keys.
- **`luamemo/db.lua` — pgmoon only.** `lapis.db` detection and all HTTP
  adapters removed. A URL parser (`parse_db_url`) handles `MEMO_DB_URL`.
  `M.reset()` forces reconnect (useful in long-lived processes after a
  config change). Public API unchanged: `query`, `escape_literal`,
  `escape_identifier`, `interpolate_query`, `delete`.
- **`luamemo/cli/api.lua`** — new single-operation Lua dispatcher.
  Each invocation reads a JSON object from stdin, calls the appropriate
  `luamemo.*` library function, and writes the JSON result to stdout.
  Commands: `write`, `write-many` (NDJSON stream), `search`, `recent`,
  `get`, `update`, `delete`, `summarize`, `promote`, `consolidate`,
  `kg-query`, `kg-assert`, `kg-invalidate`, `kg-timeline`, `secret-list`,
  `secret-store`, `secret-delete`, `secret-execute`, `context`.
  Used by both `cli/memo` (Bash → Lua pipe) and `mcp/server.lua` (direct
  `require` calls).
- **`mcp/server.lua` — direct lib calls, no curl.** All 11 tool handlers
  now call `store.*`, `summarizer.*`, `secrets.*` directly. Removed:
  `MEMO_URL`, `MEMO_TOKEN`, `http_request()`, `shell_quote()`,
  `urlencode()`, `build_query()`. Config: `MEMO_DB_URL`, `MEMO_SCOPE`,
  `MEMO_MASTER_KEY`, `MEMO_SECRETS_FILE`, `MEMO_DEBUG`.
- **`cli/memo` — all curl removed.** Every subcommand now pipes a JSON
  payload through `lua -e "require('luamemo.cli.api').dispatch('cmd')"`.
  `memo calibrate` Phase 4 pipes `calibrate.run({--scan})` output directly
  into `api.dispatch('write-many')`. No HTTP server running required.
- **Pre-release security and correctness audit — all findings fixed:**
  - `secrets`: constant-time HMAC comparison; key length stripped from error
    messages; path traversal guard in `execute_with_secret` multipart upload;
    full SSRF IP-range blocking (localhost, 127.x, 169.254.x, 10.x,
    192.168.x, 172.16–31.x, ::1) added alongside existing scheme guard;
    multipart boundary now uses `crypto.random_bytes` (CSPRNG) instead of
    `math.random`; `os.execute` chmod exit-code check fixed for Lua 5.1
    (non-zero integer is a failure, not `false`); `_read_file` deduplication
    removed (delegates to `util.read_file`).
  - `store`: `M.recent` now honours `kind` filter and `offset` pagination
    arguments (previously silently ignored); temporal `until` bound key
    corrected to `args["until"]` (was `args.until_`, never matched callers).
  - `store`, `cli/api`, `mcp/server`: `store.write` returns `(row, err, action)`;
    all three callers now destructure in the correct order (previously `action`
    and `err` were swapped, causing error messages to be silently discarded).
  - `calibrate`: all three `io.popen` sites shell-quote the `root` and
    `range`/`dir` arguments to prevent command injection via CLI flags.
  - `mcp/server`: DB password redacted from `MEMO_DEBUG=1` startup log;
    `tools/list` and `prompts/list` responses are now sorted alphabetically
    (deterministic across runs).
  - `summarizers`: memory body clipped to 1500 chars before sending to
    summarizer LLM to prevent oversized prompts.
- **`luamemo/util.lua` — centralised shared helpers.** All previously
  duplicated one-liners across adapters, CLI modules, and dispatchers now
  delegate to a single source of truth:
  `trim`, `read_file`, `to_bool`, `load_submodule`, `check_http`,
  `sql_id_list`, `clamp_check`, `clip`, `parse_scores`.
  Every module that previously had its own copy now `require("luamemo.util")`.

## 0.2.4 — 2026-05-07

- **`memo context QUERY`** — new CLI subcommand that assembles a compact,
  prompt-injection-ready context block from `memory_search` + optional KG
  facts in a single call. Zero cloud dependency: uses the already-configured
  local embedder. Supports `--scope`, `--limit`, `--no-kg`, and
  `--format text|json`.
- **KG facts injected into `session_start` prompt** — `prompts/get` now
  fetches live facts from `/kg/query` for the requested scope and prepends
  a "Ground truth facts (knowledge graph — treat as authoritative)" block
  before the free-text memory guidance. Degrades silently when no facts exist
  or the KG table has not been migrated.
- **`memo consolidate`** — new CLI subcommand backed by `POST /consolidate`
  and `memory_consolidate` MCP tool. Runs three maintenance phases:
  - Phase 1 (always): set `importance = 0` on memories whose effective
    importance (after decay) has fallen below `decay_threshold` (default 0.05).
  - Phase 2 (always): fetch up to `max_rows` memories, compute pairwise cosine
    similarity via union-find, report near-duplicate clusters
    (`similarity_threshold` default 0.85).
  - Phase 3 (only if a non-noop summarizer is configured): merge each cluster
    into a single summary row via `replace_with_summary`.
  Use `--dry-run` to inspect without applying any changes.
- `store.find_decayed(opts)` and `store.find_clusters(opts)` added.
- `summarizer.consolidate(opts)` added.
- **MCP `prompts` capability** added to `mcp/server.lua`. Advertises
  `prompts: {}` in `initialize` capabilities and implements `prompts/list`
  and `prompts/get`. A single built-in prompt, `session_start`, gives any
  MCP client (Claude Desktop, Cursor, Copilot Agent Mode, …) a standard
  hook to load persistent context at the start of every session and write
  key decisions as work progresses. Accepts optional `scope` and `project`
  arguments; defaults to `MEMO_SCOPE` env var.
- **Tighter tool descriptions**: `memory_search`, `memory_write`, and
  `memory_recent` now include explicit guidance on *when* to call them
  so clients that don't invoke `session_start` still get nudged correctly.
- `SERVER_VERSION` bumped to `"0.2.4"` to match library version.
- **`memo calibrate`** replaces `memo init` entirely. Three-phase command:
  - Phase 1 (no server required): host probe (GPU, Docker, Ollama, RAM) +
    embedder recommendation + ready-to-paste `setup({...})` snippet.
  - Phase 2: corpus health check (requires `MEMO_URL`).
  - Phase 3: codebase ingest — automatically scans agent instruction files
    (`.github/copilot-instructions.md`, `AGENTS.md`, `.cursorrules`, …),
    ADR/decision documents, top-level markdown (`README`, `ARCHITECTURE`, …),
    tagged source comments (`ARCH:`, `DECISION:`, `DESIGN:`), and recent git
    commits. Uses `dedup_strategy = "update"` so reruns refresh content
    without duplicating. KG cursor (`calibrate last_commit`) makes git
    scanning incremental on subsequent runs. Scope auto-detected from
    `MEMO_SCOPE` → git remote basename → directory name.
  `luamemo.cli.init` removed; `luamemo.cli.calibrate` added to rockspec.

---

## 0.2.3 — 2026-05-07

- **Remove web UI** (`luamemo/web.lua` deleted). The `memo` CLI already
  covers all web UI functionality (`search`, `recent`, `get`, `update`,
  `delete`) with better agent ergonomics (pipeable, no browser needed).
  `M.web` removed from `init.lua`.
- **Drop `lapis` dependency** from rockspec. The library never `require("lapis")`
  — `routes.lua` accepts a Lapis `app` object supplied by the host, and
  `db.lua` pcall-detects `lapis.db` opportunistically. Lapis remains supported
  as a host framework; it is no longer a required install.
- **Fix `db_table` default**: `"lapis_memory"` → `"lm_memories"` in
  `init.lua`. The table was renamed in 0.2.0 but the default config value
  was not updated, causing fresh installs to query the wrong table name.
- **Fix `memo migrate` SQL**: all `lapis_memory` table/index/trigger names
  updated to `lm_memories` to match `schema.sql` and the migration files.
- **Fix `memo` CLI `require` path**: `require('lapis_memory.cli…')` →
  `require('luamemo.cli…')` — the old path has never worked since the
  package rename.
- README: removed `lua-openssl` from the hard-dependencies description;
  updated architecture diagram and flow descriptions to remove Web UI
  references.

---

## 0.2.2 — 2026-05-07

- **Fix `decode_body` in `routes.lua`**: the old early-return on
  `next(self.params)` caused the JSON request body to be silently ignored
  on any route that has URL path params (e.g. `:name`). This broke
  `POST /secrets/:name/execute` — the `url`, `method`, `headers`, and
  `body` fields from the JSON body were never read. The fix merges URL
  params first, then overlays JSON body fields so both are always available.

---

## 0.2.1 — 2026-05-07

- **`luamemo.crypto`**: new pure-Lua AES-256-CBC + HMAC-SHA256 module.
  Zero C dependencies — uses `bit` (LuaJIT/OpenResty), `bit32` (Lua 5.2),
  or a pure-Lua fallback with a precision-safe `lshift`. CSPRNG reads
  `/dev/urandom` with an xorshift64* fallback.
- **`luamemo.secrets` rewritten** to use `luamemo.crypto` exclusively.
  Removes the `resty.aes` / `lua-openssl` multi-backend detection block.
  ⚠ Secrets encrypted with the `lua-openssl` backend (v0.2.0) must be
  re-stored after upgrading — the on-disk format is the same
  (`iv_hex:ct_hex:mac_hex`) but the AES implementation differs.
- **Drop `lua-openssl` dependency** from rockspec. Pure-Lua crypto makes
  the C extension unnecessary.

---

## 0.2.0 — 2026-05-06

- `luamemo/util.lua`: extracted `clip()` and `parse_scores()` helpers shared
  across `store.lua` and `rerank.lua`.
- `luamemo/db.lua`: portable PostgreSQL adapter — delegates to `lapis.db`
  inside OpenResty; creates a direct `pgmoon` connection outside (plain Lua,
  CLI, eval harnesses). Config keys: `pg_host`, `pg_port`, `pg_database`,
  `pg_user`, `pg_password`; falls back to standard `PG*` env vars.
- `luamemo/http.lua`: portable HTTP client — uses `resty.http` inside
  OpenResty workers; falls back to `ssl.https` / `socket.http` outside.
- Security hardening: constant-time token comparison in `routes.lua`;
  HMAC-SHA256 authentication tag on all encrypted secrets; CSRF double-submit
  cookie in `web.lua`; input length caps on all HTTP endpoints.

---

## 0.1.3 — 2026-05-05

### ⚠ Breaking changes (upgrade from 0.1.2)

- **Secrets ciphertext format changed.** `secrets.lua` now stores secrets as
  `iv_hex:ct_hex:mac_hex` (16-byte IV + HMAC-SHA256 authentication tag).
  The v0.1.2 format was `salt_hex:ct_hex` (8-byte salt, no MAC).
  **Existing secrets stored with v0.1.2 cannot be decrypted by v0.1.3.**
  Before upgrading: record the plaintext values of any stored secrets,
  delete them from the `lm_secrets` table, upgrade the library, then
  re-store them with the new version. The v0.1.3 format adds integrity
  verification (HMAC) that the v0.1.2 format lacked.

- **Portability refactor** — the library no longer requires OpenResty at runtime:
  - `luamemo/http.lua`: new portable HTTP client abstraction. Uses
    `resty.http` (non-blocking cosockets) when running inside an OpenResty
    worker; falls back to `ssl.https` / `socket.http` (luasec / luasocket)
    in plain-Lua environments such as CLI tools, test harnesses, and non-web
    Lua apps. `resty.http` cannot be used outside OpenResty (no cosocket API),
    and `socket.http` cannot be used inside OpenResty (blocking I/O stalls the
    worker). Both paths are therefore required — they are not redundant.
  - All HTTP adapters (`embed.lua`, every reranker, every summarizer) and
    `secrets.lua` now use `luamemo.http` instead of `resty.http` directly.
  - `luamemo/secrets.lua`: all `resty.aes` / `resty.random` /
    `resty.string` replaced with `lua-openssl` (`openssl.cipher`,
    `openssl.rand`, `openssl.hmac`). Ciphertext format updated to
    `iv_hex:ct_hex:mac_hex` (16-byte IV; was 8-byte salt). Pure-Lua hex
    helpers; no OpenResty dependency at all.
  - `luamemo/db.lua`: new portable PostgreSQL abstraction. In
    OpenResty, delegates to `lapis.db` (nginx connection pool, type
    coercion). Outside OpenResty, creates a pgmoon connection from
    `pg_host`/`pg_port`/`pg_database`/`pg_user`/`pg_password` config
    keys or the standard `PGHOST`/`PGPORT`/`PGDATABASE`/`PGUSER`/
    `PGPASSWORD` env vars. All modules (`store`, `kg`, `summarizer`,
    `tune_weights`, `init`, `web`) now use `luamemo.db` instead of
    `lapis.db` directly. pgmoon already handles type coercion
    (int→number, bool→boolean, NULL→nil) identically to lapis.db, so
    no adapter layer is needed.
  - Rockspec: added `luamemo.db` module; added `pgmoon >= 1.13`
    dependency; updated summary to reflect Lua-first portability.

- **Secrets management** (`luamemo.secrets`): encrypted API-key storage
  with the `execute_with_secret` design principle. Secrets are AES-256-CBC
  encrypted at rest with a master key that is never persisted in the database.
  `execute_with_secret` substitutes `{secret}` server-side in HTTP request
  URLs, headers, and bodies — the raw value never crosses the LLM context
  boundary. There is no `get_secret` API.
  - Key resolution: `master_key_path` (file/Docker secret) →
    `master_key_env` (env var name) → `master_key` (explicit in config).
    No key = secrets disabled; all other features work normally.
  - Lua API: `M.secrets.store()`, `M.secrets.list()`,
    `M.secrets.delete()`, `M.secrets.execute_with_secret()`,
    `M.secrets.enabled()`. Re-exported as `memory.secrets.*`.
  - HTTP routes: `GET /secrets`, `POST /secrets`,
    `POST /secrets/:name/delete`, `POST /secrets/:name/execute`.
  - MCP tools: `secret_list`, `secret_store`, `secret_delete`,
    `secret_execute` — all bridging to the HTTP routes.
  - Migration `005_lm_secrets.sql` adds the `lm_secrets` table.
  - Documented in README "Secrets Management" section.

- **Web UI (read-only)**: new sub-app `luamemo.web` mountable via
  `memory.web.register(app, { prefix = "/memory/ui" })`. Pure-Lua HTML
  rendering (no etlua dependency on the host), inline CSS, paginated
  list (`GET /memory/ui`) and detail (`GET /memory/ui/:id`) pages.
  Reuses `cfg.auth_fn` and `cfg.before_request` for authorisation. Shows
  importance, decay-adjusted weight, and the JSON tags/metadata blobs.
  Search box + scope dropdown + kind filter on the list page: with `?q=`
  the page runs hybrid `store.search`; without it, scope/kind filter the
  paginated browse.
  Inline edit form (title, body, importance, decay_rate, tags JSON,
  metadata JSON) and a delete button on the detail page. Both POST routes
  protected by a double-submit-cookie CSRF token (`lm_csrf` cookie +
  hidden form field, constant-ish-time compare). Invalid tags/metadata
  JSON redirects with an inline flash error.
  Documented in `examples/web_ui.md` (mount + QA recipe).
- **Eval harness vs LongMemEval**: pure-Lua benchmark harness under
  `eval/`. `eval/datasets/longmemeval.lua` loads the published dataset
  and flattens chat sessions into per-question scoped memories. `eval/run.lua`
  ingests the haystack into a dedicated `luamemo_eval` table, runs
  hybrid search, and writes a `results.json`. `eval/score.lua` reports
  R@1 / R@5 / R@10 overall and per `question_type`. Dataset download via
  `scripts/download_eval.sh` (Apache-2.0). Decay weighting is bypassed in
  eval (`ignore_decay = true`); dedup is disabled so every haystack
  session lands as its own row. See `eval/README.md`.
- **Background summarizer**: pluggable summarizer adapters
  (`noop` / `ollama` / `openai`) compress old, low-weight memories into a
  single `kind="summary"` row whose `metadata.summarized_ids` records what
  it replaced. Triggered by an OpenResty `ngx.timer.every` on worker 0
  (configurable interval; 0 disables), the manual `POST
  /api/memory/summarize` endpoint, or the new `memo summarize` CLI
  command. Selection criterion: `weight < threshold` AND age > retention
  days. Replacement is transactional (BEGIN/COMMIT) so a failed summary
  cannot lose the originals. See `luamemo/summarizer.lua` and
  `luamemo/summarizers/`.
- **Dedup on write**: `store.write` now runs a top-1 vector pre-search in
  the same scope; near-duplicates (default cosine ≥ 0.95) are merged
  into the existing row instead of creating a new one. Configurable via
  `dedup_enabled`, `dedup_threshold`, `dedup_strategy` (`update` / `skip`
  / `append`). The HTTP `/write` response now includes `action`
  (`inserted` | `merged` | `skipped`); existing clients only consume
  `memory` so the change is backwards compatible. MCP `memory_write`
  exposes a per-call `dedup_strategy` override.
- **Importance + time decay**: every memory now carries `importance`
  (0..10, default 1.0) and `decay_rate` (0..1/day, default 0.0). Search
  ranks by `(hybrid_score × importance × exp(-decay_rate · days_since_updated))`.
  Migration `002_decay_importance.sql` adds the columns + CHECK constraints
  idempotently. Surfaced through the HTTP API, Lua API, and MCP tool
  schemas (`memory_write`, `memory_update`, `memory_search`'s new
  `ignore_decay` debug flag). See `examples/decay_importance.md`.
- **MCP server**: pure-Lua stdio Model Context Protocol bridge
  (`mcp/server.lua`) exposing 6 tools to Claude Desktop, Cursor,
  Continue.dev, Copilot Agent Mode. See `mcp/README.md`.

## 0.1 — Initial release

- pgvector-backed Lapis library
- Hybrid search (vector cosine + Postgres FTS)
- Embedder adapters: generic, Ollama, OpenAI
- HTTP API + programmatic API
- `memo` CLI
- Bundled Python embedder example (sentence-transformers)
