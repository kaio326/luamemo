# Settings

luamemo reads its settings from `MEMO_<NAME>=value` lines — in a settings file or
in the environment. Every setting it knows is listed below; `memo config list`
shows the value of each one in force and where it comes from.

## Where settings live

| Where | Holds | Written by |
|---|---|---|
| `<project>/.luamemorc` | this project's settings: its database, its embedder | `memo calibrate`, `memo config set` |
| `~/.luamemorc` | defaults for every project on this machine | `memo config set --user` |
| the environment | `MEMO_*` variables of your shell (an MCP client started through `memo mcp` passes none) | you |

A later source wins: the environment < `~/.luamemorc` < the project's
`.luamemorc`. **The project** is the one named by `memo calibrate --root DIR` /
`memo mcp --project DIR`, else `MEMO_PROJECT` when set, else the nearest
directory from where you are, upward, that holds a `.luamemorc` — so `memo` works
the same from any subfolder of a project (the home directory's own `~/.luamemorc`
is the user file, never a project) — else the current directory. `memo mcp`, the
MCP server an MCP client starts, finds the project the same way from the client's
working directory, so the client's config needs no `MEMO_*` variables. (Started
directly as `luajit mcp/server.lua`, the server reads the same files, but there a
variable the client's config passes wins.) `~/.memorc`, the older name of the user file, is no longer
read: `memo calibrate` moves its settings into `~/.luamemorc` (a setting already
there is kept) and removes it.

- **Settings files are data.** Each line is `MEMO_NAME=value` (an `export` in
  front is allowed). `'Single quotes'` keep a value literally; `"double quotes"`
  and bare values expand `$NAME`, `${NAME}` and a leading `~/`; a bare value ends
  at ` #`. Nothing in the file is ever run.
- **A project's `.luamemorc` is used when memo wrote it or you trusted it.** One
  committed to git came with the repository, and one in a downloaded folder (a zip,
  a tarball, a copy) came with it — not from you — and could point the database or
  the embedder somewhere else, with your vault's keys in its headers. luamemo
  ignores such a file (and says so) until you review it and run `memo config trust`
  — once per machine, and again whenever the file changes (a `git pull`, an edit by
  hand). memo's own writes (`memo calibrate`, `memo config set`) keep it trusted. The
  `.luamemorc` that `memo calibrate` writes is kept out of git.
- **A project's file never names code to run.** `MEMO_LUA`, `MEMO_LIB_SQLITE3`,
  `MEMO_LIB_SODIUM` and `MEMO_GGUF_SHIM` come only from the environment and
  `~/.luamemorc`; in a project's file they are ignored (and memo says so).
- **Names that begin with `MEMO__` are memo's own** (the program it starts for
  background work, the environment it was started with). No settings file sets
  them, not even `~/.luamemorc`: memo ignores such a line and says so.
- **No credential goes into a settings file.** A header that needs an API key
  refers to the vault instead: store the key with `memo secret-store NAME` (it
  asks for the value without echoing it), then
  `memo config set MEMO_EMBEDDER_HEADERS '{"Authorization": "Bearer {secret:NAME}"}'`.
  The key is read from the vault when a request is made and masked in errors;
  `memo config set` refuses a plain-text credential.
- **People change settings; agents only read them.** `memory_status` with
  `details: true` lists every setting, its value and its source; no MCP tool
  changes one — a new embedder, for instance, makes every stored vector
  incomparable until `memo reembed --all`. A running MCP server picks up a change
  when it restarts.

## `memo config`

```bash
memo config list [--json]            # every setting: value and where it comes from
memo config get KEY                  # the value in force
memo config set KEY VALUE [--user]   # checked (type, range, allowed words), then written
memo config unset KEY [--user]       # removed from that one file; says what applies then, and from where
memo config check                    # values that don't parse, MEMO_ names luamemo doesn't read
memo config trust                    # use this project's .luamemorc as it is now (one memo didn't write)
memo config list --markdown          # the reference tables below
```

`KEY` is `MEMO_DEDUP_THRESHOLD`, `DEDUP_THRESHOLD` or `dedup_threshold`. `set`
writes the project's `.luamemorc` (with `--user`: `~/.luamemorc`) and says when a
change needs `memo reembed --all` or a new `memo calibrate` run. `unset` removes
the key (under any of its names) from that same file only, then says what applies
instead: the default, the environment, or the other file, with the command that
removes it there. A project file memo did not write is left alone until
`memo config trust`. luamemo warns
once about a `MEMO_` name it doesn't read — naming the closest setting — and
about names older versions read (`MEMO_DB_URL`, `MEMO_SECRETS_FILE`, …), saying
what replaced them. A value that doesn't parse is ignored with a warning, except
for the few settings marked below where a mistake must stop luamemo, or its
language model, instead.

## Reference

*Accepts*: what the setting takes. *Default*: what applies while it is unset
(— : nothing is set; the feature is off, or the module decides).

<!-- settings:begin — generated by `memo config list --markdown` from luamemo/settings.lua; edit the table there, then regenerate this block (eval/tests/test_settings.lua checks it) -->
### Project

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_DB` | text | — | The project's database: a name (a file in ~/.local/share/luamemo) or a path. memo calibrate gives each project its own. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_SCOPE` | text | — | This project's scope: MCP tools, memo write, memo brief and memo sense use it when a call names none. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_MCP_TOOLS` | `all` · `core` | `all` | The tools the MCP server offers: all, or core — brief, search, write, recent, get, update, delete, promote, sense, status, the code map and secret_list / secret_execute: fewer tool descriptions in every session's context. The others stay on memo. |

### Embedder

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_EMBEDDER` | `hash` · `static` · `gguf_ffi` · `hash_learned` · `projected` | `hash` | In-process embedder, used when MEMO_EMBEDDER_URL is unset: hash (pure Lua, word-level), static (pure Lua, a Model2Vec model's word vectors — MEMO_STATIC_MODEL), gguf_ffi (a GGUF model run through llama.cpp — MEMO_GGUF_MODEL), hash_learned / projected (hash or another base with a projection learned from use; the base unchanged until one is trained). Changing it: `memo reembed --all`. An invalid value stops luamemo (it is never ignored). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_STATIC_MODEL` | text | — | The static embedder's model (MEMO_EMBEDDER=static): a model luamemo lists, installed by memo model install (potion-base-8M-f16: 256 dimensions, 14.6 MB; potion-base-8M-q8: the same in 8 bits, 7.5 MB; potion-base-8M: in full precision, 29.5 MB), or a folder's path (anything with a "/": ./my-model) holding a Model2Vec model luamemo can read — model.safetensors with one F32, F16 or I8 (with its F32 "scales") "embeddings" table (no per-token "weights"), a tokenizer.json with BERT's uncased WordPiece (or its compact tokenizer.wordpiece), config.json optional. No default: memo calibrate picks potion-base-8M-q8 when the machine has less than 1 GiB of memory available, potion-base-8M-f16 otherwise; unset, the static embedder refuses to start. Changing it: `memo reembed --all`. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_EMBEDDER_URL` | text | — | HTTP embedder endpoint; when set, it is used instead of the in-process one. Changing it: `memo reembed --all`. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_EMBEDDER_ADAPTER` | `generic` · `ollama` · `openai` · `openai_compatible` · `tei` · `voyage` · `cohere` · `deepseek` · `anthropic` | `generic` | Request format of the HTTP embedder. Changing it: `memo reembed --all`. An invalid value stops luamemo (it is never ignored). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_EMBEDDER_MODEL` | text | — | Model the HTTP embedder is asked for. Changing it: `memo reembed --all`. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_GGUF_MODEL` | text | — | The .gguf model file of the in-process GGUF embedder (MEMO_EMBEDDER=gguf_ffi). Changing it: `memo reembed --all`. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). Older name, still read: `MEMO_GEMMA_MODEL`. |
| `MEMO_EMBED_DIM` | whole number ≥ 1 | `384` | Vector size the embedder returns. Changing it: `memo reembed --all`. An invalid value stops luamemo (it is never ignored). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_EMBEDDER_HEADERS` | JSON object | `{}` | Extra HTTP headers for the embedder, a JSON object; a credential as {secret:NAME} (memo secret-store). |
| `MEMO_EMBED_PROMPTS` | text | `none` | Task prompts for the embedder: none, auto (the model's own — EmbeddingGemma's task: / title: prefixes, nomic-embed-text's search_query: / search_document:) or {"query":"…{text}…","document":"…{text}…"}. Changing it: `memo reembed --all`. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_EMBEDDER_INPUT_TYPE` | text | — | Input type sent to cohere (default search_document) or voyage (default: none). Changing it: `memo reembed --all`. |
| `MEMO_EMBEDDER_NUM_CTX` | whole number ≥ 1 | — | Context size asked of an ollama embedder (default: the model's). |
| `MEMO_EMBED_TIMEOUT_MS` | whole number ≥ 1 | `30000` | Timeout of one embedding request (ms). |
| `MEMO_EMBED_MAX_CHARS` | whole number ≥ 1 | — | Longer text is cut to this many characters before embedding (the row is flagged); unset: no limit. |
| `MEMO_PROJECTED_BASE` | text | — | Base embedder of the projected embedder (hash, gguf_ffi, …). Changing it: `memo reembed --all`. |
| `MEMO_GGUF_NCTX` | whole number ≥ 1 | — | Context size of the in-process GGUF embedder (unset: the context the model was trained with, at most 8192 — EmbeddingGemma 2 reads 8K, EmbeddingGemma-300M 2K). Older name, still read: `MEMO_GEMMA_NCTX`. |
| `MEMO_GGUF_NGL` | whole number ≥ -1 | `0` | GPU layers for the GGUF embedder: 0 CPU, N layers, -1 all. Older name, still read: `MEMO_GEMMA_NGL`. |
| `MEMO_GGUF_THREADS` | whole number ≥ 1 | — | CPU threads the in-process models (the GGUF embedder and the language model, whichever engine runs it) compute with, in the foreground: a search, a write, memo sense (unset: llama.cpp's own choice; 4 on luamemo's own engine, or the machine's when it has fewer). Background maintenance uses MEMO_MAINTAIN_THREADS instead. |
| `MEMO_GGUF_SHIM` | text | — | Path of the GGUF shim (default: the one gguf/build.sh makes, ~/.local/share/luamemo/native/gguf_shim.so; memo gguf install sets this). Older name, still read: `MEMO_GEMMA_SHIM`. |
| `MEMO_CA_FILE` | text | — | A PEM certificate (or CA) trusted for https:// calls besides the system's — a self-hosted service's. Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_SKIP_EMBED_PROBE` | true / false | `false` | Skip the embedder check at startup. |
| `MEMO_ENSURE_READY_RETRY_SECS` | whole number ≥ 0 | `10` | While the embedder is down, retry it at most once per this many seconds (0: on every call). |

### Writes

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_DEFAULT_SCOPE` | text | `global` | Scope of a memory written without one (and without MEMO_SCOPE). |
| `MEMO_DEFAULT_IMPORTANCE` | number, 0–10 | `1` | Importance of a memory written without one (0–10, a ranking weight). |
| `MEMO_DEFAULT_DECAY_RATE` | number, 0–1 | `0` | Daily decay of a memory written without one (0: none). |
| `MEMO_DEDUP_ENABLED` | true / false | `true` | Check each write for a near-identical memory in its scope. |
| `MEMO_DEDUP_THRESHOLD` | number, 0–1 | `0.9` | Similarity at which a write counts as a duplicate — and, unless their own settings are set, a miss, a group to merge and an observation to reinforce: one definition of "the same memory". Unset: the value measured for the embedder in use (hash 0.90, EmbeddingGemma 2 0.95), else 0.95 (memo doctor says when it is unmeasured). |
| `MEMO_DEDUP_STRATEGY` | `update` · `skip` · `append` | `update` | On a duplicate: update (merge into it), skip, or append (keep both). |
| `MEMO_DEDUP_CANDIDATE_LIMIT` | whole number ≥ 1 | `1000` | Rows a batch write compares against, per scope. |
| `MEMO_PATTERNS_ENABLED` | true / false | `true` | Extract first-person preferences ("I prefer …") from writes into companion memories. |
| `MEMO_PATTERNS_MAX_BODY_CHARS` | whole number ≥ 0 | `5000` | Longer bodies are not scanned for preferences. |

### Search

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_HYBRID_WEIGHTS` | JSON object | `{"fts":0.5,"vector":0.5}` | Blend of the vector and text scores: {"vector": …, "fts": …}. Unset: the blend measured for the embedder in use — hash {"vector": 0.5, "fts": 0.5}, any other {"vector": 0.7, "fts": 0.3}. A weight left out comes from that default; a search's own hybrid_weights overrides this one key by key the same way. |
| `MEMO_IMPORTANCE_CURVE` | `bonus` · `linear` · `sqrt` · `log` | `bonus` | How a memory's importance counts in ranking. bonus: relevance ranks, importance lifts a score by at most MEMO_IMPORTANCE_BONUS (a near-tie goes to the more important memory), and a relevant core memory — tier 3: an org directive, an escalated mistake, importance 9 or more — comes first (RETRIEVAL_TUNING.md). sqrt, log (log2(1+importance)) and linear multiply the relevance by the importance itself — the order until November 2026, kept for comparison: with a dense embedder the most important memories then come first for unrelated questions. |
| `MEMO_IMPORTANCE_BONUS` | number, 0–1 | `0.1` | With MEMO_IMPORTANCE_CURVE=bonus: the largest share importance can add to a score — × (1 + this × log(1+importance)/log 11): importance 10 adds all of it, importance 1 about a third, 0 nothing. |
| `MEMO_OBS_MAX_SLOTS` | whole number ≥ 0 | `3` | Observations listed after the memories of a search (0: none). |
| `MEMO_PERSON_NAME_BOOST` | number ≥ 0 | `0.15` | Score boost for a memory naming a capitalised name from the query. |
| `MEMO_PERSON_NAME_BOOST_ENABLED` | true / false | `true` | Apply the name boost. |
| `MEMO_QUOTED_PHRASE_BOOST` | number ≥ 0 | `0.4` | Score boost for a memory containing a quoted phrase of the query verbatim. |
| `MEMO_QUOTED_PHRASE_BOOST_ENABLED` | true / false | `true` | Apply the quoted-phrase boost. |
| `MEMO_TEMPORAL_ALPHA` | number, 0–1 | `0.2` | Strength of the time boost for a query naming a time ("last week"). |

### Reranker

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_RERANK_ENABLED` | true / false | `false` | Rerank every search of memories, not of the code map (a call can still turn it off). |
| `MEMO_RERANK_ADAPTER` | `noop` · `ollama` · `openai` · `cross_encoder` · `learned` | `noop` | Reranker: noop (word overlap), ollama, openai, cross_encoder (TEI / Cohere / Jina), learned (from use: with MEMO_FEEDBACK_ENABLED, memo maintain trains it in the background and promotes a model only if it beats the current ranking on held-out data and finds at least as many memories first by their own titles; until then the order is untouched). |
| `MEMO_RERANK_URL` | text | — | Reranker endpoint. |
| `MEMO_RERANK_MODEL` | text | — | Reranker model. |
| `MEMO_RERANK_HEADERS` | JSON object | `{}` | Extra HTTP headers for the reranker, a JSON object; a credential as {secret:NAME}. |
| `MEMO_RERANK_TIMEOUT_MS` | whole number ≥ 1 | `30000` | Timeout of one rerank request (ms). |
| `MEMO_RERANK_TOP_N` | whole number ≥ 1 | `20` | Results the reranker sees per search (a cost cap). |
| `MEMO_RERANK_EPSILON` | number, 0–1 | `0` | learned reranker: chance that a result's score is jittered, so new results still get seen (0: off). |

### Summarizer

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_SUMMARIZER_ADAPTER` | `auto` · `noop` · `gguf` · `ollama` · `openai` | `auto` | Summarizer: auto (the language model, MEMO_GEN_MODEL, when one is configured and loads; else noop), noop (no model — joins the memories), gguf (that model, in-process), ollama, openai (each with its URL and model). ollama and openai are used when you ask (memory_summarize, memo consolidate), never by the scheduled background maintenance: that runs only on this machine's own model. |
| `MEMO_SUMMARIZER_URL` | text | — | Summarizer endpoint. |
| `MEMO_SUMMARIZER_MODEL` | text | — | Summarizer model. |
| `MEMO_SUMMARIZER_HEADERS` | JSON object | `{}` | Extra HTTP headers for the summarizer, a JSON object; a credential as {secret:NAME}. |
| `MEMO_SUMMARIZER_TIMEOUT_MS` | whole number ≥ 1 | `60000` | Timeout of one summarizer request (ms). |
| `MEMO_SUMMARIZER_INTERVAL_SECONDS` | whole number ≥ 0 | `86400` | Summarize automatically — one batch, in the background, started by a write — at most this often per scope (a day); 0: only on demand. What is folded is archived and reviewed, not deleted. Only with the in-process model (or none): a remote summarizer is never used in the background. |
| `MEMO_SUMMARIZER_WEIGHT_THRESHOLD` | number ≥ 0 | `0.5` | Memories weighing less than this (importance × decay) are summarized … |
| `MEMO_SUMMARIZER_RETENTION_DAYS` | whole number ≥ 0 | `30` | … once older than this many days. |
| `MEMO_SUMMARIZER_BATCH_SIZE` | whole number ≥ 1 | `20` | Memories per summary. |
| `MEMO_SUMMARIZER_MAX_BATCHES` | whole number ≥ 1 | `5` | Summaries per run (a cost cap). |

### Maintenance

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_AUTO_DIGEST_ENABLED` | true / false | `true` | Writes keep memory maintained — tiers, consolidation, decay, the review of folded memories — by starting the digest in the background when it is due (MEMO_AUTO_DIGEST_INTERVAL). Older name, still read: `MEMO_AUTO_DIGEST`. |
| `MEMO_AUTO_DIGEST_INTERVAL` | whole number ≥ 0 | `3600` | At most one automatic maintenance per scope per this many seconds. |
| `MEMO_DIGEST_PROMOTE_TIER2_AT` | whole number ≥ 1 | `3` | How many memories (proof) an observation needs, and not be stale, before the tier-1 memories it holds move to tier 2. |
| `MEMO_DIGEST_PROMOTE_TIER3_AT` | whole number ≥ 1 | `5` | Times a mistake recurs (a mistake, or a direct command) before its tier-2 memory moves to tier 3 (core); never on an organization's shared scope. |
| `MEMO_MAINTENANCE_BACKGROUND` | true / false | `true` | The digest, scheduled summaries and the review of folded memories run in a separate background process (memo maintain), silent, started by the write that makes them due (and, for a review that is due or the usage log's prune, by the session brief, once a day). false: inside that write (a language model can stall it for a minute); the brief then starts nothing, and no automatic backup is taken (run memo maintain or memo backup yourself). |
| `MEMO_BACKUP_INTERVAL_HOURS` | whole number ≥ 0 | `24` | Background maintenance (memo maintain) takes a backup of the database when the last one it took is older than this many hours, before it changes anything: the same copy as memo backup, checked (PRAGMA integrity_check) and kept in &lt;data dir&gt;/backups as &lt;name&gt;-auto-&lt;id&gt;-&lt;date-time&gt;.db (&lt;id&gt;: 8 hex digits of the database's path). Not with MEMO_MAINTENANCE_BACKGROUND=false (no background run then). 0: never. |
| `MEMO_BACKUP_KEEP` | whole number ≥ 1 | `7` | How many of those automatic backups of a database are kept: the newest; an older one is removed when a new one is taken — except, once the database holds less than half the memories an earlier backup holds, the newest backup that still holds at least half, kept until you delete it (the session brief names it). Backups made with memo backup are never removed. |
| `MEMO_MAINTAIN_THREADS` | whole number ≥ 1 | `2` | CPU threads the in-process models compute with inside memo maintain (a summary, the digest's embeddings) — the background run a write starts, and one run by hand; the background run also has a lower priority (nice 10), so it never competes with the agent at full speed. The code map's background refresh is run the same way. |
| `MEMO_INDEX_REFRESH` | true / false | `true` | The code map is brought up to date before it is read (index_search, index_outline, index_explore, index_status; memo index search, …): only the files that changed are read, and only the code whose text changed is embedded. false: only by memo index update or memo index refresh, run by hand. |
| `MEMO_INDEX_REFRESH_BUDGET_MS` | whole number ≥ 0 | `2000` | How long a read of the code map waits for the changed files to be indexed (ms). What is left then goes on in the background (memo index refresh; with MEMO_MAINTENANCE_BACKGROUND=false, at the next read), and the answer says how many files are still out of date. The same limit holds for the repository's rules (MEMO_RULES) that changed, before a memory search too; there the next search goes on with the rest. |
| `MEMO_RULES` | true / false | `true` | The rules a repository keeps for coding agents (CLAUDE.md, AGENTS.md, .claude/rules, .github/copilot-instructions.md, .github/instructions, .cursor/rules, GEMINI.md) are kept as memories of the highest tier, in a scope of their own, rules:&lt;project&gt;, that only the files change: memo calibrate, memo index ingest, memo index update and memo index rules load them, and a changed file is read again before they are used. false: none are kept, and the ones there are removed. |
| `MEMO_FOLD_GRACE_DAYS` | whole number ≥ 0 | `30` | Days a memory folded into a summary or an observation is kept, hidden, before it is reviewed. Review: delete it if it was not shown useful or its facts are in the summary; correct the summary (and wait again) if not, or if the summary drops a negation the original holds (useful or not); a decision, or a memory of importance 3 or more, on a language model's summary is held instead of deleted (kept hidden, held again at each review until its summary is marked wrong or gone); restore it if what it was folded into is gone (raw conversation folded by the digest excepted: deleted unless it was ever useful). A deletion is recorded in the maintenance log first, and not made if that cannot be written. |
| `MEMO_FOLD_MAX_REVIEWS` | whole number ≥ 0 | `2` | Corrections of the summary one folded memory may cause; past this it is restored instead of deleted. |
| `MEMO_FOLD_MIN_COVERAGE` | number, 0–1 | `0.6` | Share of a folded memory's concrete tokens (numbers, identifiers, file names) its summary must keep, if the memory was ever useful, for it to be deleted. |
| `MEMO_FOLD_USEFUL_OFFERS` | whole number ≥ 1 | `3` | Searches that offered a folded memory (the usage log) after which it counts as shown useful, besides any praise or direct command. |
| `MEMO_DIGEST_GRACE_DAYS` | whole number ≥ 0 | `30` | Days an ephemeral (tier 0) memory is kept once consolidated, before its review (unset: MEMO_FOLD_GRACE_DAYS). |
| `MEMO_DIGEST_ESCALATE_ALPHA` | number, 0–1 | `0.4` | How fast recurring mistakes escalate a memory in the digest. The more mistakes (a mistake, or a direct command) behind a group of not-yet-digested tier-0 notes that no observation matches (see MEMO_CONSOLIDATE_REINFORCE_THRESHOLD), the higher the digest lifts its best note: at 0.4 tier 1 after 2 mistakes, tier 2 after 4, tier 3 after 15 (an organization's shared scope stops at tier 2), and its importance up to a matching value between 0 and 1 if that is higher. The higher this number, the fewer mistakes each step takes. Moving an existing tier-2 memory to tier 3 is MEMO_DIGEST_PROMOTE_TIER3_AT. |
| `MEMO_DIGEST_IDLE_SECONDS` | whole number ≥ 0 | `1800` | Not used any more (0.5.2): the digest runs from a write, at most once per MEMO_AUTO_DIGEST_INTERVAL, and from memo maintain — never because a scope has gone quiet. Kept so a config that sets it still loads. |
| `MEMO_CONSOLIDATE_THRESHOLD` | number, 0–1 | `0.9` | Similarity at which memories are grouped into an observation, and at which memo consolidate treats two as duplicates (unset: the dedup threshold). The digest groups its tier-0 notes at it too: which group is escalated for its mistakes, which notes are archived together (memo digest --threshold overrides that grouping only). |
| `MEMO_CONSOLIDATE_MAX_GROUP` | whole number ≥ 0 | `8` | memo consolidate never merges a group of near-duplicates larger than this (a long chain of similar memories is not one memory); it is only reported. 0: no limit. |
| `MEMO_CONSOLIDATE_REINFORCE_THRESHOLD` | number, 0–1 | `0.9` | Similarity at which a group reinforces an existing observation — and so, in the digest, is not escalated for its mistakes but reinforced into it (unset: the dedup threshold; measured, 0.75 matched 99.5 % of unrelated memories). |
| `MEMO_CONSOLIDATE_LOG_ERRORS` | true / false | `false` | Report, in the consolidation's result (and the digest's errors), a summarizer that failed for a cluster: its observation then falls back to the best member's text. |
| `MEMO_CORPUS_HEALTH_CHECK` | true / false | `false` | Print memo doctor's corpus warnings (truncation) at startup. |

### Learning from use

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_LEARN_AUTO` | true / false | `true` | memo maintain trains each scope's learned reranker when it is due (MEMO_LEARN_INTERVAL_DAYS) and enough of the usage log has accumulated; the gate promotes a model only if it beats the current ranking on held-out data and finds at least as many memories first by their own titles (a scope with too few memories to check that is skipped). Only where MEMO_RERANK_ADAPTER is learned and MEMO_FEEDBACK_ENABLED is on. |
| `MEMO_LEARN_INTERVAL_DAYS` | whole number ≥ 0 | `7` | At most one training attempt per scope per this many days. |
| `MEMO_SENSE_NUDGE` | true / false | `false` | The Claude Code prompt hook reminds the agent, in one line of its context (not shown to you), to save what a message settles when it may settle something: an approval of what the agent proposed, an instruction or a rule, a fact or a change you report, a reference. The agent judges whether it does; a question alone never sets it off. A check of the words, no model: it fires on about half of the prompts and costs about 40 tokens each time. (The hook waits for memo nudge on every prompt, about 35 ms of memo's start-up, with this on or off.) Each check is recorded in this database (when, the scope, the session, whether it fired and why; never the text) for memo usage, which reports how often it fired and what the agent wrote after it. Off by default while it is measured. |
| `MEMO_FEEDBACK_ENABLED` | true / false | `false` | Log every search (its text, the scope and the ids it returned, in this database; the ones that found nothing too) and detect missed memories. It is what the learned reranker trains on and what memo usage reads. Off by default because it keeps what was asked; older searches are removed (MEMO_FEEDBACK_RETENTION_DAYS says when, and what stays). If the project has joined an organization that shares more than signals, the queries go there too. |
| `MEMO_FEEDBACK_RETENTION_DAYS` | whole number ≥ 0 | `90` | How long the usage log keeps a search, and the prompt hook's nudge a check (MEMO_SENSE_NUDGE), in days (0: forever). Past it, a search stays only if a reinforcement labels it (it is the newest search offering that memory in the 10 minutes before a praise, direct command, mistake or miss) — that is what the learned reranker trains on — and so does a row adopted from an organization. A folded memory counts as shown useful (MEMO_FOLD_USEFUL_OFFERS) only by the searches still in the log: keep this above the longer of MEMO_FOLD_GRACE_DAYS and MEMO_DIGEST_GRACE_DAYS. |
| `MEMO_MISS_THRESHOLD` | number, 0–1 | `0.9` | Similarity at which a new write reveals a memory a search missed (unset: the dedup threshold — one definition of "the same memory"). |
| `MEMO_GEN_MODEL` | text | — | The language model, in-process, for every generative feature: memo sense --generative, the scheduled summaries (MEMO_SUMMARIZER_ADAPTER=auto), consolidate's merge and the wording of the digest's observations. gemma-4-E2B (memo model install gemma-4-E2B), or the path of a folder that holds that model's file: run by luamemo's own engine, which needs its C kernels (memo nn install). Or the path of an instruct .gguf: run by the GGUF runtime (memo gguf), or as MEMO_GEN_BACKEND says. memo doctor says which engine runs it and what is missing. |
| `MEMO_GEN_BACKEND` | `auto` · `llama` · `nn` | `auto` | What runs a .gguf language model: llama (the GGUF runtime, llama.cpp), nn (luamemo's own engine, with its C kernels: memo nn install; for now it can run two families, SmolLM2 and Qwen3.5 (not its mixture-of-experts models, and converted without the layers that predict further tokens: convert_hf_to_gguf.py --no-mtp), and says why not for any other file) or auto (llama). One that can't run the file says why; the other is never used in its place. gemma-4-E2B, or a folder with it, always runs on luamemo's own engine. With an invalid value, no .gguf language model runs until it is corrected. |
| `MEMO_GEN_MARKUP` | `gemma4` · `gemma` · `chatml` · `granite` | — | Chat format of a .gguf language model's turns (gemma-4-E2B's is known): gemma4 (&lt;\|turn&gt;), gemma (Gemma 1–3's &lt;start_of_turn&gt;), chatml (&lt;\|im_start\|&gt;) or granite (&lt;\|start_of_role\|&gt;). Unset: read from the chat template the model ships; a model with none, or one in another format, gets no prompt until this is set (memo doctor shows what was found). Set, no template is read: the template's default system turn and its empty thinking block are then not sent — leave it unset for a model whose template names its format. With an invalid value, no .gguf language model runs until it is corrected. |
| `MEMO_GEN_NCTX` | whole number ≥ 1 | `4096` | Context size of the language model, in tokens: the prompt and the answer (at most what the model was trained with, on luamemo's own engine). |
| `MEMO_GEN_NGL` | whole number ≥ -1 | `0` | GPU layers for a language model on the GGUF runtime: 0 CPU, N layers, -1 all. luamemo's own engine computes on the CPU. |

### Federation (org mode)

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_ROLE` | `solo` · `dev` · `org` | `solo` | solo, dev (implied by MEMO_ORG_URL) or org (this instance is the org central). An invalid value stops luamemo (it is never ignored). |
| `MEMO_ORG_URL` | text | — | dev: the org central's address (local network / VPN only). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_ORG_FINGERPRINT` | text | — | dev: the central's key fingerprint, pinned (from the org admin). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_ORG_IDENTITY` | text | — | dev: user:&lt;email&gt; to pair as (default: git's user.email). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_ORG_NAME` | text | — | org: the org's name (its scope is org:&lt;name&gt;). |
| `MEMO_ORG_SHARE` | `triples` · `signals` | `triples` | dev: push feedback with the query text and when each event and search happened (triples), or with neither (signals). An invalid value stops luamemo (it is never ignored). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_ORG_SYNC_TTL` | whole number ≥ 0 | `900` | dev: the org replica is synced again once this many seconds old. |
| `MEMO_ORG_PROPOSE` | true / false | `true` | dev: propose proven project knowledge to the org with each push (triples only). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_ORG_PROPOSE_SCOPES` | comma-separated list | — | dev: only these repo: scopes may propose, comma-separated (default: every repo: scope). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |
| `MEMO_ORG_PROPOSALS` | true / false | `true` | org: take the devs' knowledge proposals into the review queue. |
| `MEMO_ORG_KNOWLEDGE_DECAY` | number, 0–1 | `0.01` | org: daily decay of approved knowledge (being used restarts its clock). |
| `MEMO_ORG_PREFIX` | text | `/federation` | dev: the path of the central's federation API (memo serve --prefix). |
| `MEMO_FEDERATION_DIR` | text | — | The per-user luamemo directory: this device's keys, the org registry, the vault key and the list of trusted settings files (default ~/.config/luamemo). Set only in your shell, `memo calibrate` offers to save it in `.luamemorc` (an MCP client starts the server without your shell's settings). |

### Secrets vault

| Setting | Accepts | Default | Meaning |
|---|---|---|---|
| `MEMO_MASTER_KEY_PATH` | text | — | File holding the vault's key (64 hex characters). Default: ~/.config/luamemo/vault.key, which the first memo secret-store creates. |
| `MEMO_MASTER_KEY_ENV` | text | — | Name of an environment variable holding the master key. |
| `MEMO_MASTER_KEY` | text | — | The master key itself — prefer MEMO_MASTER_KEY_PATH (never shown; not written by memo config). |

### Other variables

Read from the environment where they are used (not from `memo config`).

| Variable | Meaning |
|---|---|
| `MEMO_BRIEF_TIMEOUT` | Seconds memo brief may take before it gives up (default 5) — it runs from session-start hooks. |
| `MEMO_DEBUG` | 1: the MCP server logs every JSON-RPC message to stderr; memo brief adds the database error. |
| `MEMO_HOOK_COOLDOWN_SECS` | Claude Code's post-message hook saves at most once per this many seconds (default 300). |
| `MEMO_HOOK_MAX_CHARS` | Characters a capture hook keeps per message (default 500). |
| `MEMO_HOOK_MAX_MESSAGES` | Messages a capture hook saves from the transcript (default 20). |
| `MEMO_INDEX_NO_CTAGS` | 1: memo index never uses universal-ctags. |
| `MEMO_LIB_SODIUM` | Load this libsodium instead of the system's (a path). |
| `MEMO_LIB_SQLITE3` | Load this libsqlite3 instead of the system's (a path). |
| `MEMO_LUA` | The LuaJIT interpreter memo runs: a name or a path (default: luajit). |
| `MEMO_NO_MAINTENANCE` | 1: luamemo never starts a background process of its own (memo maintain, the code map's memo index refresh) — `memo eval` and the test runner set it, so a scratch database does not grow a process of its own; set it yourself when you run a benchmark runner directly. |
| `MEMO_PROJECT` | The project directory whose .luamemorc memo reads and writes (default: the nearest directory from here up that holds a .luamemorc, else the current one; memo calibrate --root and memo mcp --project win over it). |
| `MEMO_PROJECTION_W` | The projected embedder's weights file (default luamemo/projection_W.json, relative to the working directory). |
<!-- settings:end -->
