-- luamemo.settings
-- Every setting luamemo reads, in one table: its name in .luamemorc and the environment
-- (MEMO_<KEY>), its config key, type, default, range and meaning. luamemo's default
-- config is built from it; the CLI and the MCP server read the environment through it
-- (from_env); `memo config` checks and writes values with it; `memory_status` lists the
-- effective values and where each came from. Settings are changed by people (memo
-- config, or editing .luamemorc) — MCP only reads them.
--
--   settings.LIST                  → { entry, … } in display order
--   settings.get(name)             → the entry of a MEMO_ name or a config key | nil
--   settings.defaults()            → a new config table holding every default
--   settings.parse(entry, text)    → value | nil, err    (type and range checked)
--   settings.format(entry, value)  → the text written to .luamemorc
--   settings.show(entry, value)    → the text shown (a credential masked)
--   settings.from_env(get)         → { key = value }, { problem, … }, { fatal, … }
--   settings.unknown(names)        → { { name, suggestion | retired }, … }
--   settings.env_names()           → the MEMO_ variables set in this process
--   settings.read_file(path)       → { MEMO_NAME = text } from a .luamemorc
--   settings.files(dir)            → the project / user settings files, read
--   settings.load_files(dir)       → for the MCP server: the files into the environment
--   settings.effective(cfg, files, getenv) → { { entry, value, source }, … }
--   settings.view(cfg, files, getenv)      → the same, as shown text (memory_status)
--   settings.plain_credentials(entry, value) → header names holding a plain credential
--
-- Entry: env (MEMO_ name), key (config key — absent for the few settings read straight
-- from the environment), type ("string" | "number" | "integer" | "boolean" | "list" |
-- "json"), default (also luamemo's config default), implied (the value in force when
-- unset that the embedder / module applies itself — shown, never put in the config; a
-- function of the config when it depends on another setting), min / max, values
-- (allowed strings), group, doc, reembed (a change makes stored vectors incomparable
-- with new ones), headers (HTTP headers: a credential is written {secret:NAME}, a vault
-- reference), secret (never shown, never written by memo config), mcp_env (the MCP
-- server needs it: set only in the shell, memo calibrate offers to save it in the
-- project's .luamemorc — a client starts the server without the shell's environment),
-- aliases (older names, still read),
-- wrong (what follows from an invalid value, where the module that reads the setting refuses
-- to work with one: the warning says it in the place of "ignored"),
-- strict (an invalid value stops luamemo instead of falling back to the default —
-- failing closed: a mistyped embedder must not write vectors into another embedding
-- space, MEMO_ORG_SHARE=signal must not fall back to sending query text).

local M = {}

local L = {}
local function S(e) L[#L + 1] = e end

-- ── project ─────────────────────────────────────────────────────────────────
S{ env = "MEMO_DB", key = "db", type = "string", group = "project", mcp_env = true,
   doc = "The project's database: a name (a file in ~/.local/share/luamemo) or a path. memo calibrate gives "
      .. "each project its own." }
S{ env = "MEMO_SCOPE", type = "string", group = "project", mcp_env = true,
   doc = "This project's scope: MCP tools, memo write, memo brief and memo sense use it when a call names none." }
S{ env = "MEMO_MCP_TOOLS", type = "string", group = "project", values = { "all", "core" }, default = "all",
   doc = "The tools the MCP server offers: all, or core — brief, search, write, recent, get, update, delete, "
      .. "promote, sense, status, the code map and secret_list / secret_execute: fewer tool descriptions in "
      .. "every session's context. The others stay on memo." }

-- ── embedder ────────────────────────────────────────────────────────────────
S{ env = "MEMO_EMBEDDER", key = "embedder_local", type = "string", group = "embedder",
   implied = function(cfg) if not cfg.embedder_url then return "hash" end end,
   values = { "hash", "static", "gguf_ffi", "hash_learned", "projected" }, reembed = true, mcp_env = true,
   strict = true,
   doc = "In-process embedder, used when MEMO_EMBEDDER_URL is unset: hash (pure Lua, word-level), static (pure "
      .. "Lua, a Model2Vec model's word vectors — MEMO_STATIC_MODEL), gguf_ffi (a GGUF model run through "
      .. "llama.cpp — MEMO_GGUF_MODEL), hash_learned / projected (hash or another base with a projection learned "
      .. "from use; the base unchanged until one is trained)." }
S{ env = "MEMO_STATIC_MODEL", key = "static_model", type = "string", group = "embedder", reembed = true,
   mcp_env = true,
   doc = "The static embedder's model (MEMO_EMBEDDER=static): a model luamemo lists, installed by memo model "
      .. "install (potion-base-8M-f16: 256 dimensions, 14.6 MB; potion-base-8M-q8: the same in 8 bits, 7.5 MB; "
      .. "potion-base-8M: in full precision, 29.5 MB), or a folder's path (anything with a \"/\": ./my-model) "
      .. "holding a Model2Vec model luamemo can read — model.safetensors with one F32, F16 or I8 (with its F32 "
      .. "\"scales\") \"embeddings\" table (no per-token \"weights\"), a tokenizer.json with BERT's uncased "
      .. "WordPiece (or its compact tokenizer.wordpiece), config.json optional. No default: memo calibrate picks "
      .. "potion-base-8M-q8 when the machine has less than 1 GiB of memory available, potion-base-8M-f16 otherwise; "
      .. "unset, the static embedder refuses to start." }
S{ env = "MEMO_EMBEDDER_URL", key = "embedder_url", type = "string", group = "embedder", reembed = true,
   mcp_env = true, doc = "HTTP embedder endpoint; when set, it is used instead of the in-process one." }
S{ env = "MEMO_EMBEDDER_ADAPTER", key = "embedder_adapter", type = "string", default = "generic",
   values = { "generic", "ollama", "openai", "openai_compatible", "tei", "voyage", "cohere", "deepseek",
              "anthropic" },
   group = "embedder", reembed = true, mcp_env = true, strict = true, doc = "Request format of the HTTP embedder." }
S{ env = "MEMO_EMBEDDER_MODEL", key = "embedder_model", type = "string", group = "embedder", reembed = true,
   mcp_env = true, doc = "Model the HTTP embedder is asked for." }
S{ env = "MEMO_GGUF_MODEL", key = "gguf_model", type = "string", group = "embedder", reembed = true,
   mcp_env = true, aliases = { "MEMO_GEMMA_MODEL" },
   doc = "The .gguf model file of the in-process GGUF embedder (MEMO_EMBEDDER=gguf_ffi)." }
S{ env = "MEMO_EMBED_DIM", key = "embed_dim", type = "integer", default = 384, min = 1, group = "embedder",
   reembed = true, mcp_env = true, strict = true, doc = "Vector size the embedder returns." }
S{ env = "MEMO_EMBEDDER_HEADERS", key = "embedder_headers", type = "json", default = {}, headers = true,
   group = "embedder",
   doc = "Extra HTTP headers for the embedder, a JSON object; a credential as {secret:NAME} (memo secret-store)." }
S{ env = "MEMO_EMBED_PROMPTS", key = "embed_prompts", type = "string", default = "none", group = "embedder",
   reembed = true, mcp_env = true,
   doc = "Task prompts for the embedder: none, auto (the model's own — EmbeddingGemma's task: / title: prefixes, "
      .. "nomic-embed-text's search_query: / search_document:) or {\"query\":\"…{text}…\",\"document\":\"…{text}…\"}." }
S{ env = "MEMO_EMBEDDER_INPUT_TYPE", key = "embedder_input_type", type = "string", group = "embedder",
   reembed = true, doc = "Input type sent to cohere (default search_document) or voyage (default: none)." }
S{ env = "MEMO_EMBEDDER_NUM_CTX", key = "embedder_num_ctx", type = "integer", min = 1, group = "embedder",
   doc = "Context size asked of an ollama embedder (default: the model's)." }
S{ env = "MEMO_EMBED_TIMEOUT_MS", key = "embed_timeout_ms", type = "integer", default = 30000, min = 1,
   group = "embedder", doc = "Timeout of one embedding request (ms)." }
S{ env = "MEMO_EMBED_MAX_CHARS", key = "embed_max_chars", type = "integer", min = 1, group = "embedder",
   doc = "Longer text is cut to this many characters before embedding (the row is flagged); unset: no limit." }
S{ env = "MEMO_PROJECTED_BASE", key = "projected_base", type = "string", group = "embedder", reembed = true,
   doc = "Base embedder of the projected embedder (hash, gguf_ffi, …)." }
S{ env = "MEMO_GGUF_NCTX", key = "gguf_n_ctx", type = "integer", min = 1, group = "embedder",
   aliases = { "MEMO_GEMMA_NCTX" }, doc = "Context size of the in-process GGUF embedder (unset: the context the model was trained with, at most 8192 — EmbeddingGemma 2 reads 8K, EmbeddingGemma-300M 2K)." }
S{ env = "MEMO_GGUF_NGL", key = "gguf_n_gpu", type = "integer", implied = 0, min = -1, group = "embedder",
   aliases = { "MEMO_GEMMA_NGL" }, doc = "GPU layers for the GGUF embedder: 0 CPU, N layers, -1 all." }
S{ env = "MEMO_GGUF_THREADS", key = "gguf_threads", type = "integer", min = 1, group = "embedder",
   doc = "CPU threads the in-process models (the GGUF embedder and the language model, whichever engine runs it) compute with, in the foreground: a search, a write, memo sense (unset: llama.cpp's own choice; 4 on luamemo's own engine, or the machine's when it has fewer). Background maintenance uses MEMO_MAINTAIN_THREADS instead." }
S{ env = "MEMO_GGUF_SHIM", key = "gguf_shim_path", type = "string", group = "embedder",
   aliases = { "MEMO_GEMMA_SHIM" }, doc = "Path of the GGUF shim (default: the one gguf/build.sh makes, ~/.local/share/luamemo/native/gguf_shim.so; memo gguf install sets this)." }
S{ env = "MEMO_CA_FILE", type = "string", group = "embedder", mcp_env = true,
   doc = "A PEM certificate (or CA) trusted for https:// calls besides the system's — a self-hosted service's." }
S{ env = "MEMO_SKIP_EMBED_PROBE", key = "skip_embed_probe", type = "boolean", default = false,
   group = "embedder", doc = "Skip the embedder check at startup." }
S{ env = "MEMO_ENSURE_READY_RETRY_SECS", key = "ensure_ready_retry_secs", type = "integer", default = 10,
   min = 0, group = "embedder",
   doc = "While the embedder is down, retry it at most once per this many seconds (0: on every call)." }

-- ── writes ──────────────────────────────────────────────────────────────────
S{ env = "MEMO_DEFAULT_SCOPE", key = "default_scope", type = "string", default = "global", group = "writes",
   doc = "Scope of a memory written without one (and without MEMO_SCOPE)." }
S{ env = "MEMO_DEFAULT_IMPORTANCE", key = "default_importance", type = "number", default = 1.0, min = 0,
   max = 10, group = "writes", doc = "Importance of a memory written without one (0–10, a ranking weight)." }
S{ env = "MEMO_DEFAULT_DECAY_RATE", key = "default_decay_rate", type = "number", default = 0.0, min = 0,
   max = 1, group = "writes", doc = "Daily decay of a memory written without one (0: none)." }
S{ env = "MEMO_DEDUP_ENABLED", key = "dedup_enabled", type = "boolean", default = true, group = "writes",
   doc = "Check each write for a near-identical memory in its scope." }
S{ env = "MEMO_DEDUP_THRESHOLD", key = "dedup_threshold", type = "number", min = 0, max = 1,
   implied = function(cfg) return (M.same_memory_default(cfg)) end, group = "writes",
   doc = "Similarity at which a write counts as a duplicate — and, unless their own settings are set, a miss, a group to merge and an observation to reinforce: one definition of \"the same memory\". Unset: the value measured for the embedder in use (hash 0.90, EmbeddingGemma 2 0.95), else 0.95 (memo doctor says when it is unmeasured)." }
S{ env = "MEMO_DEDUP_STRATEGY", key = "dedup_strategy", type = "string", default = "update",
   values = { "update", "skip", "append" }, group = "writes",
   doc = "On a duplicate: update (merge into it), skip, or append (keep both)." }
S{ env = "MEMO_DEDUP_CANDIDATE_LIMIT", key = "dedup_candidate_limit", type = "integer", default = 1000, min = 1,
   group = "writes", doc = "Rows a batch write compares against, per scope." }
S{ env = "MEMO_PATTERNS_ENABLED", key = "patterns_enabled", type = "boolean", default = true, group = "writes",
   doc = "Extract first-person preferences (\"I prefer …\") from writes into companion memories." }
S{ env = "MEMO_PATTERNS_MAX_BODY_CHARS", key = "patterns_max_body_chars", type = "integer", default = 5000,
   min = 0, group = "writes", doc = "Longer bodies are not scanned for preferences." }

-- ── search ──────────────────────────────────────────────────────────────────
S{ env = "MEMO_HYBRID_WEIGHTS", key = "hybrid_weights", type = "json",
   implied = function(cfg) return (M.blend_default(cfg)) end, group = "search",
   doc = "Blend of the vector and text scores: {\"vector\": …, \"fts\": …}. Unset: the blend measured for the embedder "
      .. "in use — hash {\"vector\": 0.5, \"fts\": 0.5}, any other {\"vector\": 0.7, \"fts\": 0.3}. A weight left out "
      .. "comes from that default; a search's own hybrid_weights overrides this one key by key the same way." }
S{ env = "MEMO_IMPORTANCE_CURVE", key = "importance_curve", type = "string", default = "bonus",
   values = { "bonus", "linear", "sqrt", "log" }, group = "search",
   doc = "How a memory's importance counts in ranking. bonus: relevance ranks, importance lifts a score by at most MEMO_IMPORTANCE_BONUS (a near-tie goes to the more important memory), and a relevant core memory — tier 3: an org directive, an escalated mistake, importance 9 or more — comes first (RETRIEVAL_TUNING.md). sqrt, log (log2(1+importance)) and linear multiply the relevance by the importance itself — the order until November 2026, kept for comparison: with a dense embedder the most important memories then come first for unrelated questions." }
S{ env = "MEMO_IMPORTANCE_BONUS", key = "importance_bonus", type = "number", default = 0.10, min = 0, max = 1, group = "search",
   doc = "With MEMO_IMPORTANCE_CURVE=bonus: the largest share importance can add to a score — × (1 + this × log(1+importance)/log 11): importance 10 adds all of it, importance 1 about a third, 0 nothing." }
S{ env = "MEMO_OBS_MAX_SLOTS", key = "obs_max_slots", type = "integer", default = 3, min = 0, group = "search",
   doc = "Observations listed after the memories of a search (0: none)." }
S{ env = "MEMO_PERSON_NAME_BOOST", key = "person_name_boost", type = "number", default = 0.15, min = 0,
   group = "search", doc = "Score boost for a memory naming a capitalised name from the query." }
S{ env = "MEMO_PERSON_NAME_BOOST_ENABLED", key = "person_name_boost_enabled", type = "boolean", default = true,
   group = "search", doc = "Apply the name boost." }
S{ env = "MEMO_QUOTED_PHRASE_BOOST", key = "quoted_phrase_boost", type = "number", default = 0.40, min = 0,
   group = "search", doc = "Score boost for a memory containing a quoted phrase of the query verbatim." }
S{ env = "MEMO_QUOTED_PHRASE_BOOST_ENABLED", key = "quoted_phrase_boost_enabled", type = "boolean",
   default = true, group = "search", doc = "Apply the quoted-phrase boost." }
S{ env = "MEMO_TEMPORAL_ALPHA", key = "temporal_alpha", type = "number", default = 0.2, min = 0, max = 1,
   group = "search", doc = "Strength of the time boost for a query naming a time (\"last week\")." }

-- ── rerank ──────────────────────────────────────────────────────────────────
S{ env = "MEMO_RERANK_ENABLED", key = "rerank_enabled", type = "boolean", default = false, group = "rerank",
   doc = "Rerank every search of memories, not of the code map (a call can still turn it off)." }
S{ env = "MEMO_RERANK_ADAPTER", key = "rerank_adapter", type = "string", default = "noop",
   values = { "noop", "ollama", "openai", "cross_encoder", "learned" }, group = "rerank",
   doc = "Reranker: noop (word overlap), ollama, openai, cross_encoder (TEI / Cohere / Jina), learned (from use: with MEMO_FEEDBACK_ENABLED, memo maintain trains it in the background and promotes a model only if it beats the current ranking on held-out data and finds at least as many memories first by their own titles; until then the order is untouched)." }
S{ env = "MEMO_RERANK_URL", key = "rerank_url", type = "string", group = "rerank", doc = "Reranker endpoint." }
S{ env = "MEMO_RERANK_MODEL", key = "rerank_model", type = "string", group = "rerank", doc = "Reranker model." }
S{ env = "MEMO_RERANK_HEADERS", key = "rerank_headers", type = "json", default = {}, headers = true,
   group = "rerank", doc = "Extra HTTP headers for the reranker, a JSON object; a credential as {secret:NAME}." }
S{ env = "MEMO_RERANK_TIMEOUT_MS", key = "rerank_timeout_ms", type = "integer", default = 30000, min = 1,
   group = "rerank", doc = "Timeout of one rerank request (ms)." }
S{ env = "MEMO_RERANK_TOP_N", key = "rerank_top_n", type = "integer", default = 20, min = 1, group = "rerank",
   doc = "Results the reranker sees per search (a cost cap)." }
S{ env = "MEMO_RERANK_EPSILON", key = "rerank_epsilon", type = "number", default = 0, min = 0, max = 1,
   group = "rerank",
   doc = "learned reranker: chance that a result's score is jittered, so new results still get seen (0: off)." }

-- ── summarizer ──────────────────────────────────────────────────────────────
S{ env = "MEMO_SUMMARIZER_ADAPTER", key = "summarizer_adapter", type = "string", default = "auto",
   values = { "auto", "noop", "gguf", "ollama", "openai" }, group = "summarizer",
   doc = "Summarizer: auto (the language model, MEMO_GEN_MODEL, when one is configured and loads; else noop), noop (no model — joins the memories), gguf (that model, in-process), ollama, openai (each with its URL and model). ollama and openai are used when you ask (memory_summarize, memo consolidate), never by the scheduled background maintenance: that runs only on this machine's own model." }
S{ env = "MEMO_SUMMARIZER_URL", key = "summarizer_url", type = "string", group = "summarizer",
   doc = "Summarizer endpoint." }
S{ env = "MEMO_SUMMARIZER_MODEL", key = "summarizer_model", type = "string", group = "summarizer",
   doc = "Summarizer model." }
S{ env = "MEMO_SUMMARIZER_HEADERS", key = "summarizer_headers", type = "json", default = {}, headers = true,
   group = "summarizer",
   doc = "Extra HTTP headers for the summarizer, a JSON object; a credential as {secret:NAME}." }
S{ env = "MEMO_SUMMARIZER_TIMEOUT_MS", key = "summarizer_timeout_ms", type = "integer", default = 60000,
   min = 1, group = "summarizer", doc = "Timeout of one summarizer request (ms)." }
S{ env = "MEMO_SUMMARIZER_INTERVAL_SECONDS", key = "summarizer_interval_seconds", type = "integer",
   default = 86400, min = 0, group = "summarizer",
   doc = "Summarize automatically — one batch, in the background, started by a write — at most this often per scope (a day); 0: only on demand. What is folded is archived and reviewed, not deleted. Only with the in-process model (or none): a remote summarizer is never used in the background." }
S{ env = "MEMO_SUMMARIZER_WEIGHT_THRESHOLD", key = "summarizer_weight_threshold", type = "number",
   default = 0.5, min = 0, group = "summarizer",
   doc = "Memories weighing less than this (importance × decay) are summarized …" }
S{ env = "MEMO_SUMMARIZER_RETENTION_DAYS", key = "summarizer_retention_days", type = "integer", default = 30,
   min = 0, group = "summarizer", doc = "… once older than this many days." }
S{ env = "MEMO_SUMMARIZER_BATCH_SIZE", key = "summarizer_batch_size", type = "integer", default = 20, min = 1,
   group = "summarizer", doc = "Memories per summary." }
S{ env = "MEMO_SUMMARIZER_MAX_BATCHES", key = "summarizer_max_batches", type = "integer", default = 5,
   min = 1, group = "summarizer", doc = "Summaries per run (a cost cap)." }

-- ── maintenance ─────────────────────────────────────────────────────────────
S{ env = "MEMO_AUTO_DIGEST_ENABLED", key = "auto_digest_enabled", type = "boolean", default = true,
   group = "maintenance", aliases = { "MEMO_AUTO_DIGEST" },
   doc = "Writes keep memory maintained — tiers, consolidation, decay, the review of folded memories — by starting the digest in the background when it is due (MEMO_AUTO_DIGEST_INTERVAL)." }
S{ env = "MEMO_AUTO_DIGEST_INTERVAL", key = "auto_digest_interval", type = "integer", default = 3600, min = 0,
   group = "maintenance", doc = "At most one automatic maintenance per scope per this many seconds." }
S{ env = "MEMO_DIGEST_PROMOTE_TIER2_AT", key = "digest_promote_tier2_at", type = "integer", default = 3,
   min = 1, group = "maintenance", doc = "How many memories (proof) an observation needs, and not be stale, before the tier-1 memories it holds move to tier 2." }
S{ env = "MEMO_DIGEST_PROMOTE_TIER3_AT", key = "digest_promote_tier3_at", type = "integer", default = 5,
   min = 1, group = "maintenance", doc = "Times a mistake recurs (a mistake, or a direct command) before its tier-2 memory moves to tier 3 (core); never on an organization's shared scope." }
S{ env = "MEMO_MAINTENANCE_BACKGROUND", key = "maintenance_background", type = "boolean", default = true,
   group = "maintenance",
   doc = "The digest, scheduled summaries and the review of folded memories run in a separate background process (memo maintain), silent, started by the write that makes them due (and, for a review that is due or the usage log's prune, by the session brief, once a day). false: inside that write (a language model can stall it for a minute); the brief then starts nothing, and no automatic backup is taken (run memo maintain or memo backup yourself)." }
S{ env = "MEMO_BACKUP_INTERVAL_HOURS", key = "backup_interval_hours", type = "integer", default = 24, min = 0,
   group = "maintenance",
   doc = "Background maintenance (memo maintain) takes a backup of the database when the last one it took is older than this many hours, before it changes anything: the same copy as memo backup, checked (PRAGMA integrity_check) and kept in <data dir>/backups as <name>-auto-<id>-<date-time>.db (<id>: 8 hex digits of the database's path). Not with MEMO_MAINTENANCE_BACKGROUND=false (no background run then). 0: never." }
S{ env = "MEMO_BACKUP_KEEP", key = "backup_keep", type = "integer", default = 7, min = 1, group = "maintenance",
   doc = "How many of those automatic backups of a database are kept: the newest; an older one is removed when a new one is taken — except, once the database holds less than half the memories an earlier backup holds, the newest backup that still holds at least half, kept until you delete it (the session brief names it). Backups made with memo backup are never removed." }
S{ env = "MEMO_MAINTAIN_THREADS", key = "maintain_threads", type = "integer", default = 2, min = 1, group = "maintenance",
   doc = "CPU threads the in-process models compute with inside memo maintain (a summary, the digest's embeddings) — the background run a write starts, and one run by hand; the background run also has a lower priority (nice 10), so it never competes with the agent at full speed. The code map's background refresh is run the same way." }
S{ env = "MEMO_INDEX_REFRESH", key = "index_refresh", type = "boolean", default = true, group = "maintenance",
   doc = "The code map is brought up to date before it is read (index_search, index_outline, index_explore, index_status; memo index search, …): only the files that changed are read, and only the code whose text changed is embedded. false: only by memo index update or memo index refresh, run by hand." }
S{ env = "MEMO_INDEX_REFRESH_BUDGET_MS", key = "index_refresh_budget_ms", type = "integer", default = 2000, min = 0,
   group = "maintenance",
   doc = "How long a read of the code map waits for the changed files to be indexed (ms). What is left then goes on in the background (memo index refresh; with MEMO_MAINTENANCE_BACKGROUND=false, at the next read), and the answer says how many files are still out of date. The same limit holds for the repository's rules (MEMO_RULES) that changed, before a memory search too; there the next search goes on with the rest." }
S{ env = "MEMO_RULES", key = "rules_enabled", type = "boolean", default = true, group = "maintenance",
   doc = "The rules a repository keeps for coding agents (CLAUDE.md, AGENTS.md, .claude/rules, .github/copilot-instructions.md, .github/instructions, .cursor/rules, GEMINI.md) are kept as memories of the highest tier, in a scope of their own, rules:<project>, that only the files change: memo calibrate, memo index ingest, memo index update and memo index rules load them, and a changed file is read again before they are used. false: none are kept, and the ones there are removed." }
S{ env = "MEMO_FOLD_GRACE_DAYS", key = "fold_grace_days", type = "integer", default = 30, min = 0,
   group = "maintenance",
   doc = "Days a memory folded into a summary or an observation is kept, hidden, before it is reviewed. Review: delete it if it was not shown useful or its facts are in the summary; correct the summary (and wait again) if not, or if the summary drops a negation the original holds (useful or not); a decision, or a memory of importance 3 or more, on a language model's summary is held instead of deleted (kept hidden, held again at each review until its summary is marked wrong or gone); restore it if what it was folded into is gone (raw conversation folded by the digest excepted: deleted unless it was ever useful). A deletion is recorded in the maintenance log first, and not made if that cannot be written." }
S{ env = "MEMO_FOLD_MAX_REVIEWS", key = "fold_max_reviews", type = "integer", default = 2, min = 0,
   group = "maintenance",
   doc = "Corrections of the summary one folded memory may cause; past this it is restored instead of deleted." }
S{ env = "MEMO_FOLD_MIN_COVERAGE", key = "fold_min_coverage", type = "number", default = 0.6, min = 0, max = 1,
   group = "maintenance",
   doc = "Share of a folded memory's concrete tokens (numbers, identifiers, file names) its summary must keep, if the memory was ever useful, for it to be deleted." }
S{ env = "MEMO_FOLD_USEFUL_OFFERS", key = "fold_useful_offers", type = "integer", default = 3, min = 1,
   group = "maintenance",
   doc = "Searches that offered a folded memory (the usage log) after which it counts as shown useful, besides any praise or direct command." }
S{ env = "MEMO_DIGEST_GRACE_DAYS", key = "digest_grace_days", type = "integer", min = 0,
   implied = function(cfg) return M.number(cfg, "fold_grace_days") end, group = "maintenance",
   doc = "Days an ephemeral (tier 0) memory is kept once consolidated, before its review (unset: MEMO_FOLD_GRACE_DAYS)." }
S{ env = "MEMO_DIGEST_ESCALATE_ALPHA", key = "digest_escalate_alpha", type = "number", default = 0.4,
   min = 0, max = 1, group = "maintenance", doc = "How fast recurring mistakes escalate a memory in the digest. The more mistakes (a mistake, or a direct command) behind a group of not-yet-digested tier-0 notes that no observation matches (see MEMO_CONSOLIDATE_REINFORCE_THRESHOLD), the higher the digest lifts its best note: at 0.4 tier 1 after 2 mistakes, tier 2 after 4, tier 3 after 15 (an organization's shared scope stops at tier 2), and its importance up to a matching value between 0 and 1 if that is higher. The higher this number, the fewer mistakes each step takes. Moving an existing tier-2 memory to tier 3 is MEMO_DIGEST_PROMOTE_TIER3_AT." }
S{ env = "MEMO_DIGEST_IDLE_SECONDS", key = "digest_idle_seconds", type = "integer", default = 1800, min = 0,
   group = "maintenance", doc = "Not used any more (0.5.2): the digest runs from a write, at most once per MEMO_AUTO_DIGEST_INTERVAL, and from memo maintain — never because a scope has gone quiet. Kept so a config that sets it still loads." }
S{ env = "MEMO_CONSOLIDATE_THRESHOLD", key = "consolidate_threshold", type = "number", min = 0, max = 1,
   implied = function(cfg) return (M.same_memory(cfg)) end, group = "maintenance",
   doc = "Similarity at which memories are grouped into an observation, and at which memo consolidate treats two as duplicates (unset: the dedup threshold). The digest groups its tier-0 notes at it too: which group is escalated for its mistakes, which notes are archived together (memo digest --threshold overrides that grouping only)." }
S{ env = "MEMO_CONSOLIDATE_MAX_GROUP", key = "consolidate_max_group", type = "integer", default = 8, min = 0,
   group = "maintenance",
   doc = "memo consolidate never merges a group of near-duplicates larger than this (a long chain of similar memories is not one memory); it is only reported. 0: no limit." }
S{ env = "MEMO_CONSOLIDATE_REINFORCE_THRESHOLD", key = "consolidate_reinforce_threshold", type = "number",
   min = 0, max = 1, implied = function(cfg) return (M.same_memory(cfg)) end, group = "maintenance",
   doc = "Similarity at which a group reinforces an existing observation — and so, in the digest, is not escalated for its mistakes but reinforced into it (unset: the dedup threshold; measured, 0.75 matched 99.5 % of unrelated memories)." }
S{ env = "MEMO_CONSOLIDATE_LOG_ERRORS", key = "consolidate_log_errors", type = "boolean", default = false,
   group = "maintenance", doc = "Report, in the consolidation's result (and the digest's errors), a summarizer that failed for a cluster: its observation then falls back to the best member's text." }
S{ env = "MEMO_CORPUS_HEALTH_CHECK", key = "corpus_health_check", type = "boolean", default = false,
   group = "maintenance", doc = "Print memo doctor's corpus warnings (truncation) at startup." }

-- ── learning from use ───────────────────────────────────────────────────────
S{ env = "MEMO_LEARN_AUTO", key = "learn_auto", type = "boolean", default = true, group = "learning",
   doc = "memo maintain trains each scope's learned reranker when it is due (MEMO_LEARN_INTERVAL_DAYS) and enough of the usage log has accumulated; the gate promotes a model only if it beats the current ranking on held-out data and finds at least as many memories first by their own titles (a scope with too few memories to check that is skipped). Only where MEMO_RERANK_ADAPTER is learned and MEMO_FEEDBACK_ENABLED is on." }
S{ env = "MEMO_LEARN_INTERVAL_DAYS", key = "learn_interval_days", type = "integer", default = 7, min = 0, group = "learning",
   doc = "At most one training attempt per scope per this many days." }
S{ env = "MEMO_SENSE_NUDGE", key = "sense_nudge", type = "boolean", default = false, group = "learning",
   doc = "The Claude Code prompt hook reminds the agent, in one line of its context (not shown to you), to save what a message settles when it may settle something: an approval of what the agent proposed, an instruction or a rule, a fact or a change you report, a reference. The agent judges whether it does; a question alone never sets it off. A check of the words, no model: it fires on about half of the prompts and costs about 40 tokens each time. (The hook waits for memo nudge on every prompt, about 35 ms of memo's start-up, with this on or off.) Each check is recorded in this database (when, the scope, the session, whether it fired and why; never the text) for memo usage, which reports how often it fired and what the agent wrote after it. Off by default while it is measured." }
S{ env = "MEMO_FEEDBACK_ENABLED", key = "feedback_enabled", type = "boolean", default = false,
   group = "learning", doc = "Log every search (its text, the scope and the ids it returned, in this database; the ones that found nothing too) and detect missed memories. It is what the learned reranker trains on and what memo usage reads. Off by default because it keeps what was asked; older searches are removed (MEMO_FEEDBACK_RETENTION_DAYS says when, and what stays). If the project has joined an organization that shares more than signals, the queries go there too." }
S{ env = "MEMO_FEEDBACK_RETENTION_DAYS", key = "feedback_retention_days", type = "integer", default = 90, min = 0, group = "learning",
   doc = "How long the usage log keeps a search, and the prompt hook's nudge a check (MEMO_SENSE_NUDGE), in days (0: forever). Past it, a search stays only if a reinforcement labels it (it is the newest search offering that memory in the 10 minutes before a praise, direct command, mistake or miss) — that is what the learned reranker trains on — and so does a row adopted from an organization. A folded memory counts as shown useful (MEMO_FOLD_USEFUL_OFFERS) only by the searches still in the log: keep this above the longer of MEMO_FOLD_GRACE_DAYS and MEMO_DIGEST_GRACE_DAYS." }
S{ env = "MEMO_MISS_THRESHOLD", key = "miss_threshold", type = "number", min = 0, max = 1,
   implied = function(cfg) return (M.same_memory(cfg)) end, group = "learning",
   doc = "Similarity at which a new write reveals a memory a search missed (unset: the dedup threshold — one definition of \"the same memory\")." }
S{ env = "MEMO_GEN_MODEL", key = "gen_model", type = "string", group = "learning",
   doc = "The language model, in-process, for every generative feature: memo sense --generative, the scheduled summaries (MEMO_SUMMARIZER_ADAPTER=auto), consolidate's merge and the wording of the digest's observations. gemma-4-E2B (memo model install gemma-4-E2B), or the path of a folder that holds that model's file: run by luamemo's own engine, which needs its C kernels (memo nn install). Or the path of an instruct .gguf: run by the GGUF runtime (memo gguf), or as MEMO_GEN_BACKEND says. memo doctor says which engine runs it and what is missing." }
-- (a mistyped one of these two stops the .gguf: another engine, or a guessed format, would answer otherwise than asked)
local NO_GGUF_MODEL = "no .gguf language model runs until it is corrected"
S{ env = "MEMO_GEN_BACKEND", key = "gen_backend", type = "string", implied = "auto", values = { "auto", "llama", "nn" }, group = "learning",
   wrong = NO_GGUF_MODEL,
   doc = "What runs a .gguf language model: llama (the GGUF runtime, llama.cpp), nn (luamemo's own engine, with its C kernels: memo nn install; for now it can run two families, SmolLM2 and Qwen3.5 (not its mixture-of-experts models, and converted without the layers that predict further tokens: convert_hf_to_gguf.py --no-mtp), and says why not for any other file) or auto (llama). One that can't run the file says why; the other is never used in its place. gemma-4-E2B, or a folder with it, always runs on luamemo's own engine." }
S{ env = "MEMO_GEN_MARKUP", key = "gen_markup", type = "string", values = require("luamemo.chat").markups(), group = "learning",
   wrong = NO_GGUF_MODEL,
   doc = "Chat format of a .gguf language model's turns (gemma-4-E2B's is known): gemma4 (<|turn>), gemma (Gemma 1–3's <start_of_turn>), chatml (<|im_start|>) or granite (<|start_of_role|>). Unset: read from the chat template the model ships; a model with none, or one in another format, gets no prompt until this is set (memo doctor shows what was found). Set, no template is read: the template's default system turn and its empty thinking block are then not sent — leave it unset for a model whose template names its format." }
S{ env = "MEMO_GEN_NCTX", key = "gen_n_ctx", type = "integer", implied = 4096, min = 1, group = "learning",
   doc = "Context size of the language model, in tokens: the prompt and the answer (at most what the model was trained with, on luamemo's own engine)." }
S{ env = "MEMO_GEN_NGL", key = "gen_n_gpu", type = "integer", implied = 0, min = -1, group = "learning",
   doc = "GPU layers for a language model on the GGUF runtime: 0 CPU, N layers, -1 all. luamemo's own engine computes on the CPU." }

-- ── federation ──────────────────────────────────────────────────────────────
S{ env = "MEMO_ROLE", key = "role", type = "string", values = { "solo", "dev", "org" }, group = "federation",
   implied = function(cfg) return cfg.org_url and "dev" or "solo" end, strict = true,
   doc = "solo, dev (implied by MEMO_ORG_URL) or org (this instance is the org central)." }
S{ env = "MEMO_ORG_URL", key = "org_url", type = "string", group = "federation", mcp_env = true,
   doc = "dev: the org central's address (local network / VPN only)." }
S{ env = "MEMO_ORG_FINGERPRINT", key = "org_fingerprint", type = "string", group = "federation", mcp_env = true,
   doc = "dev: the central's key fingerprint, pinned (from the org admin)." }
S{ env = "MEMO_ORG_IDENTITY", key = "org_identity", type = "string", group = "federation", mcp_env = true,
   doc = "dev: user:<email> to pair as (default: git's user.email)." }
S{ env = "MEMO_ORG_NAME", key = "org_name", type = "string", group = "federation",
   doc = "org: the org's name (its scope is org:<name>)." }
S{ env = "MEMO_ORG_SHARE", key = "org_share", type = "string", default = "triples",
   values = { "triples", "signals" }, group = "federation", mcp_env = true, strict = true,
   doc = "dev: push feedback with the query text and when each event and search happened (triples), or with neither (signals)." }
S{ env = "MEMO_ORG_SYNC_TTL", key = "org_sync_ttl", type = "integer", default = 900, min = 0,
   group = "federation", doc = "dev: the org replica is synced again once this many seconds old." }
S{ env = "MEMO_ORG_PROPOSE", key = "org_propose", type = "boolean", default = true, group = "federation",
   mcp_env = true, doc = "dev: propose proven project knowledge to the org with each push (triples only)." }
S{ env = "MEMO_ORG_PROPOSE_SCOPES", key = "org_propose_scopes", type = "list", group = "federation",
   mcp_env = true, doc = "dev: only these repo: scopes may propose, comma-separated (default: every repo: scope)." }
S{ env = "MEMO_ORG_PROPOSALS", key = "org_proposals", type = "boolean", default = true, group = "federation",
   doc = "org: take the devs' knowledge proposals into the review queue." }
S{ env = "MEMO_ORG_KNOWLEDGE_DECAY", key = "org_knowledge_decay", type = "number", default = 0.01, min = 0,
   max = 1, group = "federation", doc = "org: daily decay of approved knowledge (being used restarts its clock)." }
S{ env = "MEMO_ORG_PREFIX", key = "org_prefix", type = "string", default = "/federation", group = "federation",
   doc = "dev: the path of the central's federation API (memo serve --prefix)." }
S{ env = "MEMO_FEDERATION_DIR", key = "federation_dir", type = "string", group = "federation", mcp_env = true,
   doc = "The per-user luamemo directory: this device's keys, the org registry, the vault key and the list of "
      .. "trusted settings files (default ~/.config/luamemo)." }

-- ── secrets ─────────────────────────────────────────────────────────────────
S{ env = "MEMO_MASTER_KEY_PATH", key = "master_key_path", type = "string", group = "secrets",
   doc = "File holding the vault's key (64 hex characters). Default: ~/.config/luamemo/vault.key, which the "
      .. "first memo secret-store creates." }
S{ env = "MEMO_MASTER_KEY_ENV", key = "master_key_env", type = "string", group = "secrets",
   doc = "Name of an environment variable holding the master key." }
S{ env = "MEMO_MASTER_KEY", key = "master_key", type = "string", group = "secrets", secret = true,
   doc = "The master key itself — prefer MEMO_MASTER_KEY_PATH (never shown; not written by memo config)." }

M.LIST = L

local BY = {}
for _, e in ipairs(L) do
    BY[e.env] = e
    if e.key then BY[e.key] = e end
    for _, a in ipairs(e.aliases or {}) do BY[a] = e end
end

-- MEMO_ variables luamemo's tools read that are not settings (paths, debugging, hooks):
-- name → what it does (listed in SETTINGS.md), or true for luamemo's own plumbing.
M.OTHER_VARS = {
    MEMO_PROJECT = "The project directory whose .luamemorc memo reads and writes (default: the nearest directory "
        .. "from here up that holds a .luamemorc, else the current one; memo calibrate --root and memo mcp "
        .. "--project win over it).",
    MEMO_LUA = "The LuaJIT interpreter memo runs: a name or a path (default: luajit).",
    MEMO_LIB_SQLITE3 = "Load this libsqlite3 instead of the system's (a path).",
    MEMO_LIB_SODIUM = "Load this libsodium instead of the system's (a path).",
    MEMO_DEBUG = "1: the MCP server logs every JSON-RPC message to stderr; memo brief adds the database error.",
    MEMO_BRIEF_TIMEOUT = "Seconds memo brief may take before it gives up (default 5) — it runs from session-start hooks.",
    MEMO_HOOK_MAX_MESSAGES = "Messages a capture hook saves from the transcript (default 20).",
    MEMO_HOOK_MAX_CHARS = "Characters a capture hook keeps per message (default 500).",
    MEMO_HOOK_COOLDOWN_SECS = "Claude Code's post-message hook saves at most once per this many seconds (default 300).",
    MEMO_INDEX_NO_CTAGS = "1: memo index never uses universal-ctags.",
    MEMO_PROJECTION_W = "The projected embedder's weights file (default luamemo/projection_W.json, relative to the "
        .. "working directory).",
    MEMO_NO_MAINTENANCE = "1: luamemo never starts a background process of its own (memo maintain, the code map's memo "
        .. "index refresh) — "
        .. "`memo eval` and the test runner set it, so a scratch database does not grow a process of its own; set it "
        .. "yourself when you run a benchmark runner directly.",
    MEMO_TEST_TMP = true, MEMO_API_CMD = true,
}

-- Names older luamemo versions read, and what replaced them.
local PAIRED = "org devices authenticate with their paired key now (memo calibrate pairs them)"
local NO_SERVER = "the HTTP server mode is gone; memo and the MCP server work on the database directly"
local RULE_BY_AGENT = "sensing no longer stores a rule on its own: the agent saves it (memory_write), reminded by MEMO_SENSE_NUDGE"
M.RETIRED = {
    MEMO_DB_URL = "luamemo keeps memories in a SQLite file now, named by MEMO_DB (memo calibrate sets it)",
    MEMO_SECRETS_FILE = "secrets live in the database now (memo secret-store)",
    MEMO_URL = NO_SERVER, MEMO_TOKEN = NO_SERVER,
    MEMO_ORG_TOKEN_FILE = PAIRED, MEMO_ORG_TOKEN = PAIRED, MEMO_ORG_TOKENS = PAIRED,
    MEMO_RERANK_WEIGHTS = "the learned reranker's models are kept per scope in the database now (memo learn)",
    MEMO_SENSE_CAPTURE = RULE_BY_AGENT, MEMO_SENSE_CAPTURE_SIMILARITY = RULE_BY_AGENT,
}

--- The entry of a MEMO_ name, a config key, or a name without MEMO_ (any case) | nil.
function M.get(name)
    if type(name) ~= "string" then return nil end
    local up = name:upper()
    return BY[name] or BY[up] or BY[name:lower()] or BY["MEMO_" .. up]
end

local function copy(v)
    if type(v) ~= "table" then return v end
    local t = {}
    for k, x in pairs(v) do t[k] = copy(x) end
    return t
end

--- A new config table holding every default.
function M.defaults()
    local cfg = {}
    for _, e in ipairs(L) do
        if e.key and e.default ~= nil then cfg[e.key] = copy(e.default) end
    end
    return cfg
end

-- "The same memory", measured per embedder: one definition — the lowest threshold at which a distinct memory is
-- wrongly matched at most 1 % of the time while a near-duplicate and a snapshot (what the session hooks save as a
-- conversation grows) are each found at least 95 % of the time, by eval/clustering_probe.lua on the real notes of
-- the benchmark corpus — and the value it gave for each embedder measured so far. A new embedder is measured the
-- same way and added here; until then it gets SAME_MEMORY_UNMEASURED, and memo doctor says so.
local function static_named(name)   -- (the static embedder running the model `name`: embed.model_name's rule)
    return function(cfg)
        return cfg.embedder_local == "static" and require("luamemo.embed").model_name(cfg) == name
    end
end
M.SAME_MEMORY = {
    { name = "hash", value = 0.90, match = function(cfg) return cfg.embedder_local == "hash" end,
      measured = "2026-11-27: 0.7 % wrongly matched, near-duplicates 100 %, snapshots 97.8 % (at 0.95: snapshots 51 %)" },
    { name = "EmbeddingGemma 2 (gguf_ffi)", value = 0.95,
      match = function(cfg)
          if cfg.embedder_local ~= "gguf_ffi" then return false end
          local file = tostring(M.gguf_model(cfg) or ""):lower():match("([^/]*)$") or ""
          return file:find("^embeddinggemma%-2") ~= nil
      end,
      measured = "2026-10-25, again 2026-11-27: 0.7 % wrongly matched, near-duplicates 100 %, snapshots 100 %" },
    { name = "potion-base-8M (static)", value = 0.95, match = static_named("potion-base-8M"),
      measured = "2026-12-05: 0.7 % wrongly matched, near-duplicates 100 %, snapshots 100 % (at 0.93: 2.3 % wrongly "
          .. "matched; at 0.97: snapshots 62 %)" },
    { name = "potion-base-8M-f16 (static)", value = 0.95, match = static_named("potion-base-8M-f16"),
      measured = "2026-12-12: the same table as potion-base-8M's at every threshold (0.7 % wrongly matched, "
          .. "near-duplicates 100 %, snapshots 100 %)" },
    { name = "potion-base-8M-q8 (static)", value = 0.95, match = static_named("potion-base-8M-q8"),
      measured = "2026-12-12: 0.7 % wrongly matched, near-duplicates 100 %, snapshots 100 %, as potion-base-8M's "
          .. "(at 0.90: 8.8 % wrongly matched, potion-base-8M's 9.3 %)" },
}
M.SAME_MEMORY_UNMEASURED = 0.95

--- The in-process GGUF embedder's model file → path | nil: cfg.embedder_model (what the CLI sets), cfg.gguf_model,
--- else MEMO_GGUF_MODEL or its older name MEMO_GEMMA_MODEL from the environment (a hand-built config). The one rule
--- the embedder, its prompts, the same-memory table, the embedding-space signature and memo embed use.
function M.gguf_model(cfg)
    local function set(v) return v ~= nil and v ~= "" and v or nil end
    cfg = cfg or {}
    return set(cfg.embedder_model) or set(cfg.gguf_model) or set(os.getenv("MEMO_GGUF_MODEL"))
        or set(os.getenv("MEMO_GEMMA_MODEL"))
end

-- The search blend (vector vs text scores), measured per embedder like "the same memory": the default for an
-- embedder with an entry here, BLEND_UNMEASURED for any other. A set MEMO_HYBRID_WEIGHTS wins key by key
-- (M.hybrid_weights).
M.BLEND = {
    { name = "hash", value = { vector = 0.5, fts = 0.5 }, match = function(cfg) return cfg.embedder_local == "hash" end,
      measured = "2026-12-05, plan 5.6, per question against 0.7 / 0.3: golden set MRR +0.043 [+0.004, +0.094], "
          .. "LongMemEval _s R@1 +1.0 [+0.2, +2.0]; LoCoMo +0.4 (not clear), ConvoMem and personalization identical" },
}
M.BLEND_UNMEASURED = { vector = 0.7, fts = 0.3 }

--- The blend MEMO_HYBRID_WEIGHTS means when unset, for the embedder `cfg` names → { vector, fts } (a copy), its
--- BLEND entry | nil.
function M.blend_default(cfg)
    for _, e in ipairs(M.BLEND) do
        if e.match(cfg or {}) then return { vector = e.value.vector, fts = e.value.fts }, e end
    end
    return { vector = M.BLEND_UNMEASURED.vector, fts = M.BLEND_UNMEASURED.fts }, nil
end

--- The search blend in force → { vector, fts }: a call's own blend (`call`, e.g. memory_search's hybrid_weights), else
--- MEMO_HYBRID_WEIGHTS, else the embedder's default — a weight one of them leaves out comes from the next (a set
--- {"vector": 0.6} with hash keeps hash's fts 0.5).
function M.hybrid_weights(cfg, call)
    local out = M.blend_default(cfg)
    local function over(t)
        if type(t) ~= "table" then return end
        if type(t.vector) == "number" then out.vector = t.vector end
        if type(t.fts) == "number" then out.fts = t.fts end
    end
    over((cfg or {}).hybrid_weights)   -- (not a loop over {set, call}: ipairs stops at an unset first one)
    over(call)
    return out
end

--- The static embedder's model → what MEMO_STATIC_MODEL says (a listed name or a folder's path) | nil: it has no
--- default (owner, 2026-12-12 — memo calibrate picks it for the machine, luamemo.models.pick_static). The one rule the
--- embedder, the same-memory table, the embedding-space signature and memo embed use.
function M.static_model(cfg)
    local v = (cfg or {}).static_model   -- (false: unset, as a merged config says it)
    if not v or v == "" then v = os.getenv("MEMO_STATIC_MODEL") end
    if not v or v == "" then return nil end
    return v
end

--- The measured "same memory" threshold of the embedder `cfg` names → value, its SAME_MEMORY entry | nil (unmeasured).
function M.measured_same_memory(cfg)
    for _, e in ipairs(M.SAME_MEMORY) do
        if e.match(cfg or {}) then return e.value, e end
    end
end

--- What MEMO_DEDUP_THRESHOLD means when it is unset → the measured value and its SAME_MEMORY entry, else
--- SAME_MEMORY_UNMEASURED and nil. (Its implied value: never the setting itself, or a value set to anything would read
--- as "the default".)
function M.same_memory_default(cfg)
    local measured, entry = M.measured_same_memory(cfg)
    if measured then return measured, entry end
    return M.SAME_MEMORY_UNMEASURED, nil
end

--- The similarity at which two texts count as THE SAME MEMORY: the dedup threshold (MEMO_DEDUP_THRESHOLD), else the
--- value measured for the embedder in use (M.SAME_MEMORY), else SAME_MEMORY_UNMEASURED. Everything that asks that
--- question — a duplicate write, a miss, a group to merge, an observation to reinforce — takes it from here
--- unless its own setting (`key`, e.g. "miss_threshold") is set, so changing the one changes them all.
--- → value, from: the setting that gave it (its MEMO_ name), the SAME_MEMORY entry it was measured as, or nil
--- (unmeasured: SAME_MEMORY_UNMEASURED) — what memo doctor prints beside it.
function M.same_memory(cfg, key)
    cfg = cfg or {}
    local own = key and tonumber(cfg[key])
    if own then return own, (BY[key] or {}).env or key end
    local dedup = tonumber(cfg.dedup_threshold)
    if dedup then return dedup, "MEMO_DEDUP_THRESHOLD" end
    return M.same_memory_default(cfg)
end

--- A setting by its config key: cfg's, else the setting's own default — for a module that is handed a hand-built
--- cfg (a test, a tool); a configured luamemo already holds every default.
function M.value(cfg, key)
    local v = cfg and cfg[key]
    if v ~= nil and v ~= false then return v end
    local e = M.get(key)
    return e and M.implied(e, cfg) or nil
end

--- The same, as a number (cfg's value, a numeric string, or the default) → number | nil
function M.number(cfg, key)
    local v = tonumber(cfg and cfg[key])
    if v ~= nil then return v end
    local e = M.get(key)
    return e and tonumber(M.implied(e, cfg)) or nil
end

--- The value in force when the setting is unset (its default, or what the module applies).
function M.implied(e, cfg)
    if e.default ~= nil then return copy(e.default) end
    if type(e.implied) == "function" then return e.implied(cfg or {}) end
    return e.implied
end

local TRUE = { ["1"] = true, ["true"] = true, yes = true, on = true }
local FALSE = { ["0"] = true, ["false"] = true, no = true, off = true }

local function json() return require("luamemo.json") end

-- Checks of the JSON-valued settings → nil | err.
local function check_json(e, t)
    if e.headers then
        for k, v in pairs(t) do
            if type(k) ~= "string" or not k:match("^[%w!#$%%&'*+%-.^_`|~]+$") then
                return ("%s: %q is not a header name"):format(e.env, tostring(k))
            end
            if type(v) ~= "string" or v:find("[\r\n]") then
                return ("%s: the value of %s must be one line of text"):format(e.env, k)
            end
        end
    elseif e.key == "hybrid_weights" then
        local total = 0
        for k, v in pairs(t) do
            if (k ~= "vector" and k ~= "fts") or type(v) ~= "number" or v < 0 then
                return e.env .. ' must be {"vector": number, "fts": number}, neither below 0'
            end
            total = total + v
        end
        if total <= 0 then return e.env .. ": the weights can't both be 0" end
    end
end

--- Text (.luamemorc, the environment, a command line) → value | nil, err.
function M.parse(e, text)
    if text == nil then return nil, e.env .. ": no value" end
    local s = tostring(text):match("^%s*(.-)%s*$")
    local v
    if e.type == "boolean" then
        local l = s:lower()
        if TRUE[l] then v = true elseif FALSE[l] then v = false
        else return nil, ("%s must be true or false (or 1 / 0), not %q"):format(e.env, s) end
    elseif e.type == "number" or e.type == "integer" then
        v = tonumber(s)
        if not v or v ~= v or v == math.huge or v == -math.huge then
            return nil, ("%s must be a number, not %q"):format(e.env, s)
        end
        if e.type == "integer" and v ~= math.floor(v) then
            return nil, ("%s must be a whole number, not %q"):format(e.env, s)
        end
        if (e.min and v < e.min) or (e.max and v > e.max) then
            local range = (e.min and e.max) and ("between %s and %s"):format(e.min, e.max)
                or e.min and ("at least %s"):format(e.min) or ("at most %s"):format(e.max)
            return nil, ("%s must be %s, not %s"):format(e.env, range, s)
        end
    elseif e.type == "list" then
        v = {}
        for item in s:gmatch("[^,%s]+") do v[#v + 1] = item end
        if #v == 0 then return nil, e.env .. ": empty list" end
    elseif e.type == "json" then
        local t = json().decode(s)
        if type(t) ~= "table" or t[1] ~= nil then
            return nil, ("%s must be a JSON object, not %q"):format(e.env, s)
        end
        local err = check_json(e, t)
        if err then return nil, err end
        v = t
    else
        if s == "" then return nil, e.env .. ": empty value" end
        if s:find("[\r\n]") then return nil, e.env .. ": one line only" end
        v = s
    end
    if e.values and type(v) == "string" then
        local ok = false
        for _, a in ipairs(e.values) do if a == v then ok = true end end
        if not ok then
            return nil, ("%s must be one of %s, not %q"):format(e.env, table.concat(e.values, " | "), v)
        end
    end
    return v
end

--- Value → its .luamemorc text.
function M.format(e, v)
    if v == nil then return nil end
    if e.type == "boolean" then return v and "true" or "false" end
    if e.type == "list" and type(v) == "table" then return table.concat(v, ",") end
    if type(v) == "number" or e.type == "json" and type(v) == "table" then return json().encode(v, true) end
    return tostring(v)
end

local SENSITIVE = { "auth", "key", "token", "secret", "cookie", "password" }

--- Header names in a headers value carrying a credential in plain text: an
--- Authorization / key / token / secret / cookie / password header without {secret:…}.
function M.plain_credentials(e, v)
    local bad = {}
    if not (e and e.headers) or type(v) ~= "table" then return bad end
    for name, value in pairs(v) do
        local n = tostring(name):lower()
        local sensitive = false
        for _, w in ipairs(SENSITIVE) do if n:find(w, 1, true) then sensitive = true end end
        if sensitive and not tostring(value):find("{secret:", 1, true) then bad[#bad + 1] = tostring(name) end
    end
    table.sort(bad)
    return bad
end

--- The text shown for a value: the master key never, a plain credential in a header masked.
function M.show(e, v)
    if v == nil then return nil end
    if e.secret then return "(set)" end
    if e.headers and type(v) == "table" then
        local masked = {}
        for k, x in pairs(v) do masked[k] = x end
        for _, name in ipairs(M.plain_credentials(e, v)) do masked[name] = "****" end
        return json().encode(masked, true)
    end
    local text = M.format(e, v)
    -- A URL may carry a credential (user:password@, ?key=…): shown masked — this view
    -- reaches agents (memory_status details).
    if type(text) == "string" and text:find("://", 1, true) then
        return require("luamemo.util").redact_url(text)
    end
    return text
end

--- The settings set in the environment → { key = value }, { problem, … }, { fatal, … }.
--- get(name) reads one variable; an empty value counts as unset. The first of a
--- setting's names that is set is used (the current name before its older ones). A
--- value that doesn't parse is a problem (the setting keeps its default) — or, for a
--- strict setting, fatal. Settings without a config key (MEMO_SCOPE, MEMO_CA_FILE) are
--- read where they are used.
function M.from_env(get)
    local cfg, problems, fatal = {}, {}, {}
    for _, e in ipairs(L) do
        if e.key then
            local names = { e.env }
            for _, a in ipairs(e.aliases or {}) do names[#names + 1] = a end
            for _, name in ipairs(names) do
                local raw = get(name)
                if raw ~= nil and raw ~= "" then
                    local v, err = M.parse(e, raw)
                    if v ~= nil then cfg[e.key] = v
                    elseif e.strict then fatal[#fatal + 1] = err
                    else problems[#problems + 1] = err .. " — " .. (e.wrong or "ignored") end
                    break
                end
            end
        end
    end
    return cfg, problems, fatal
end

--- The environment memo was started with, before cli/memo exported the settings files over it → a get(name) for
--- from_env / effective. cli/memo lists every key a file exported in MEMO__RC_KEYS and keeps a value such a key hid
--- in MEMO__ENV_<KEY> (_rc_export). Outside cli/memo neither is set and this is the environment itself.
function M.started_env(getenv)
    getenv = getenv or os.getenv
    local from_files = getenv("MEMO__RC_KEYS") or ""
    return function(name)
        local kept = getenv("MEMO__ENV_" .. name)
        if kept ~= nil then return kept end
        if from_files:find(" " .. name .. " ", 1, true) then return nil end
        return getenv(name)
    end
end

-- Edit distance, for "did you mean".
local function distance(a, b)
    local prev = {}
    for j = 0, #b do prev[j] = j end
    for i = 1, #a do
        local cur = { [0] = i }
        for j = 1, #b do
            local c = (a:byte(i) == b:byte(j)) and 0 or 1
            cur[j] = math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c)
        end
        prev = cur
    end
    return prev[#b]
end

--- The MEMO_ names luamemo doesn't read → { { name, suggestion?, retired? }, … }:
--- suggestion = the closest setting when close enough, retired = what replaced an old
--- name. MEMO__* are luamemo's own internal variables.
function M.unknown(names)
    local out = {}
    for _, name in ipairs(names) do
        if name:match("^MEMO_") and not name:match("^MEMO__") and not BY[name] and not M.OTHER_VARS[name] then
            local best, bd = nil, math.huge
            for _, e in ipairs(L) do
                local d = distance(name, e.env)
                if d < bd then best, bd = e.env, d end
            end
            out[#out + 1] = { name = name, retired = M.RETIRED[name],
                              suggestion = (bd <= math.max(2, math.floor(#name / 5))) and best or nil }
        end
    end
    table.sort(out, function(a, b) return a.name < b.name end)
    return out
end

--- One line about an unknown name (from M.unknown).
function M.unknown_message(u)
    if u.retired then
        return ("%s is no longer read: %s — memo config unset %s removes it from a .luamemorc"):format(u.name,
            u.retired, u.name)
    end
    return ("%s is not a luamemo setting%s"):format(u.name,
        u.suggestion and (" — did you mean " .. u.suggestion .. "?") or " (memo config list shows them all)")
end

--- The setting a name on a command line means (MEMO_X, X or the config key) → entry | nil, why (an unknown or
--- retired name, with a suggestion; a variable read only where it is used).
function M.entry_for(name)
    local e = M.get(name)
    if e then return e end
    local up = tostring(name):upper()
    local full = up:match("^MEMO_") and up or ("MEMO_" .. up)
    if M.OTHER_VARS[full] then
        return nil, full .. " is read from the environment where it is used — not a setting memo config manages"
    end
    local u = M.unknown({ full })[1]
    return nil, u and M.unknown_message(u) or ("unknown setting: " .. tostring(name))
end

--- A setting assigned from a command line (`memo config set`, `golden_run.lua rank --set`): NAME (MEMO_X, X or
--- the config key) and the value's text, checked the way every writer must — an unknown or retired name, a variable
--- read only where it is used, the master key, a value the setting refuses, a header holding a credential in plain
--- text. → entry, value | nil, why
function M.check_assignment(name, text)
    local e, why = M.entry_for(name)
    if not e then return nil, why end
    if e.secret then
        return nil, "memo config doesn't write the master key — keep it in a file (MEMO_MASTER_KEY_PATH) "
            .. "or name the variable holding it (MEMO_MASTER_KEY_ENV)"
    end
    local v, err = M.parse(e, text)
    if v == nil then return nil, err end
    local plain = M.plain_credentials(e, v)
    if #plain > 0 then
        return nil, ("%s: header %s holds a credential in plain text — store it in the vault and refer to it:\n"
            .. "  memo secret-store NAME            (paste the key; it is kept encrypted)\n"
            .. "  memo config set %s '{\"%s\": \"Bearer {secret:NAME}\"}'")
            :format(e.env, table.concat(plain, ", "), e.env, plain[1])
    end
    return e, v
end

--- The names of the MEMO_ variables set in this process.
function M.env_names()
    local ok, names = pcall(function()
        local ffi = require("luamemo.native.loader").ffi
        pcall(ffi.cdef, "extern char **environ;")
        local got, envp = pcall(function() return ffi.C.environ end)
        if not got or envp == nil then   -- macOS: environ isn't reachable through dlsym everywhere
            pcall(ffi.cdef, "char ***_NSGetEnviron(void);")
            envp = ffi.C._NSGetEnviron()[0]
        end
        local out, i = {}, 0
        while envp[i] ~= nil do
            local name = ffi.string(envp[i]):match("^(MEMO_[%w_]*)=")
            if name then out[#out + 1] = name end
            i = i + 1
        end
        return out
    end)
    return ok and names or {}
end

-- $NAME / ${NAME} and a leading ~/ in an unquoted or "double-quoted" value (cli/memo's
-- _rc_value does the same; nothing else is expanded and nothing runs).
local function expand(v)
    v = v:gsub("^~/", function() return (os.getenv("HOME") or "~") .. "/" end)
    return (v:gsub("%${?([%a_][%w_]*)}?", function(n) return os.getenv(n) or "" end))
end

--- One line of a .luamemorc → its key and its value as written (quotes and all), or nil: `KEY=value` or
--- `export KEY=value`. Every reader and writer of the files goes through this (read_file, _common.rc_set; cli/memo's
--- _load_rc is the shell's twin). luamemo's internal names (MEMO__…: the path memo runs for background work, the
--- environment it was started with) are never taken from a file.
function M.rc_line(line)
    local k, v = line:match("^%s*export%s+(MEMO_[%w_]+)=(.*)$")
    if not k then k, v = line:match("^%s*(MEMO_[%w_]+)=(.*)$") end
    if k and not k:match("^MEMO__") then return k, v end
end

--- A .luamemorc's KEY=value lines → { MEMO_NAME = text }. Values are read as `memo`
--- (the shell) reads them: 'single-quoted' literally ('\'' for a quote), "double-quoted"
--- or bare with $VAR expanded; a bare value ends at " #".
function M.read_file(path)
    local out = {}
    local f = path and io.open(path, "r")
    if not f then return out end
    for line in f:lines() do
        local k, v = M.rc_line(line)
        if k then
            if v:sub(1, 1) == "'" then
                v = (v:match("^'(.*)'%s*$") or v:sub(2)):gsub("'\\''", "'")
            elseif v:sub(1, 1) == '"' then
                v = expand(v:match('^"(.*)"%s*$') or v:sub(2)):gsub('\\(["\\$`])', "%1")
            else
                v = expand((v:gsub("%s+#.*$", ""):gsub("%s+$", "")))
            end
            out[k] = v
        end
    end
    f:close()
    return out
end

-- The working directory (getcwd — an MCP client may start the server without PWD).
local function cwd()
    local ok, dir = pcall(function()
        local ffi = require("luamemo.native.loader").ffi
        pcall(ffi.cdef, "char *getcwd(char *buf, size_t size);")
        local buf = ffi.new("char[?]", 4096)
        local p = ffi.C.getcwd(buf, 4096)
        return p ~= nil and ffi.string(p) or nil
    end)
    return (ok and dir) or os.getenv("PWD") or "."
end

-- ---------------------------------------------------------------------------
-- Trust. A project's .luamemorc is used only when memo wrote it or its user trusted it,
-- as it is now (both record its checksum; a changed file needs trusting again — memo
-- config trust). One committed to git came with the repository, and an uncommitted one
-- may have come with a download (a zip, a tarball, a copied folder): content nobody on
-- this machine wrote, which could send the memories — and the vault's secrets, through
-- {secret:NAME} headers — to a server it names (owner, 2026-10-16). cli/memo applies the
-- same rule (_rc_usable). ~/.luamemorc is the user's own.
--
-- And whatever the trust, a project's file never names code for luamemo to run or load
-- (USER_ONLY: the interpreter, the native libraries, the GGUF shim) — only the
-- environment and ~/.luamemorc do (cli/memo: _RC_USER_ONLY).
-- ---------------------------------------------------------------------------

M.USER_ONLY = { MEMO_LUA = true, MEMO_LIB_SQLITE3 = true, MEMO_LIB_SODIUM = true,
                MEMO_GGUF_SHIM = true, MEMO_GEMMA_SHIM = true }

--- The per-user list of trusted files: lines "<sha256 hex> <absolute path>".
function M.trust_file()
    local dir = os.getenv("MEMO_FEDERATION_DIR")
    if not dir or dir == "" then
        local xdg = os.getenv("XDG_CONFIG_HOME")
        dir = ((xdg and xdg ~= "") and xdg or ((os.getenv("HOME") or "") .. "/.config")) .. "/luamemo"
    end
    return dir .. "/trusted_rc"
end

-- The file's absolute, symlink-free path (as `pwd -P` gives it) and its checksum.
local function identity(path)
    local util = require("luamemo.util")
    local dir, base = path:match("^(.*)/([^/]+)$")
    if not dir then dir, base = ".", path end
    if dir == "" then dir = "/" end
    local real = util.real_dir(dir)
    local f = io.open(path, "rb")
    if not real or not f then if f then f:close() end; return nil end
    local text = f:read("*a"); f:close()
    local sodium = require("luamemo.native.sodium")
    return real .. "/" .. base, util.to_hex(sodium.sha256(text))
end

local function committed(path)
    local q = require("luamemo.util").shell_quote
    local dir, base = path:match("^(.*)/([^/]+)$")
    if not dir then dir, base = ".", path end
    return require("luamemo.util").exec_ok(
        os.execute(("git -C %s ls-files --error-unmatch -- %s >/dev/null 2>&1"):format(q(dir), q(base))))
end

--- May luamemo use the project settings file at `path`? → true | false, why | nil (no file).
function M.trusted(path)
    local f = io.open(path, "rb")
    if not f then return nil end
    f:close()
    local abs, sum = identity(path)
    local tf = io.open(M.trust_file(), "r")
    if tf and abs then
        for line in tf:lines() do
            if line == sum .. " " .. abs then tf:close(); return true end
        end
    end
    if tf then tf:close() end
    if committed(path) then
        return false, "it is committed to the repository (not written on this machine) and you haven't trusted it"
    end
    return false, "memo didn't write it as it is now (it may have come with the project, or been edited) "
        .. "and you haven't trusted it"
end

--- Trust the settings file at `path` as it is now (replacing its earlier entry). → true | nil, err
function M.trust(path)
    local abs, sum = identity(path)
    if not abs then return nil, "cannot read " .. path end
    local tf = M.trust_file()
    local keep = {}
    local r = io.open(tf, "r")
    if r then
        for line in r:lines() do
            if line ~= "" and line:match("^%S+ (.*)$") ~= abs then keep[#keep + 1] = line end
        end
        r:close()
    end
    keep[#keep + 1] = sum .. " " .. abs
    -- 0600 in the per-user config dir (forced 0700 — it holds the keyring and vault key);
    -- it records which project settings files memo wrote or the owner reviewed.
    local util = require("luamemo.util")
    util.private_dir(tf:match("^(.*)/[^/]+$"), true)
    return util.write_private(tf, table.concat(keep, "\n") .. "\n")
end

--- Is the file committed to git? (memo config trust says so.)
M.committed = committed

--- The project directory: the nearest directory from `start` (default: the working
--- directory) up that holds a .luamemorc — a subfolder of a project is that project;
--- the home directory's own file is the user file, not a project — else `start`
--- itself. cli/memo's _find_project walks the same way.
function M.project_dir(start)
    local home = (os.getenv("HOME") or ""):gsub("/+$", "")
    local d = (start and start ~= "") and start or cwd()
    d = (d:gsub("/+$", "")); if d == "" then d = "/" end
    local first = d
    while true do
        if d ~= home then
            local f = io.open((d == "/" and "" or d) .. "/.luamemorc", "r")
            if f then f:close(); return d end
        end
        if d == "/" or d == home or d == "" then return first end
        d = d:match("^(.*)/[^/]*$") or "/"
        if d == "" then d = "/" end
    end
end

--- The settings files, read: { project = …, user = … (read_file maps), paths = {
--- project, user }, dir = the project directory, untrusted = why (the project file was
--- left unread) }. The project is project_dir, else the one memo names, else
--- MEMO_PROJECT, else the nearest one up from the working directory (M.project_dir).
--- A project file committed to git that nobody trusted (M.trusted) is not read.
--- (~/.memorc, the older name of the user file, is no longer read — memo calibrate
--- moves it into ~/.luamemorc.)
function M.files(project_dir)
    local home, dir = os.getenv("HOME") or "", nil
    for _, d in ipairs({ project_dir or "", os.getenv("MEMO__PROJECT_DIR") or "", os.getenv("MEMO_PROJECT") or "" }) do
        if d ~= "" then dir = d; break end
    end
    dir = dir or M.project_dir()
    local paths = { project = dir .. "/.luamemorc", user = home .. "/.luamemorc" }
    local out = { user = M.read_file(paths.user), paths = paths, project = {}, dir = dir }
    if paths.project ~= paths.user then
        local ok, why = M.trusted(paths.project)
        if ok then out.project = M.read_file(paths.project)
        elseif ok == false then out.untrusted = why end
    end
    for k in pairs(M.USER_ONLY) do
        if out.project[k] ~= nil then
            out.project[k] = nil
            out.user_only = out.user_only or {}
            out.user_only[#out.user_only + 1] = k
        end
    end
    if out.user_only then table.sort(out.user_only) end
    return out
end

--- The line about the USER_ONLY settings a project file names (files().user_only).
function M.user_only_message(path, keys)
    return ("ignoring %s in %s — a project's settings never name code to run; set it in ~/.luamemorc "
        .. "or the environment"):format(table.concat(keys, ", "), path)
end

--- The line about a project file left unread (files().untrusted).
function M.untrusted_message(path, why)
    return ("ignoring %s — %s. Review it; if it's fine: memo config trust"):format(path, why)
end

--- For a process `memo` didn't start — the MCP server, which an MCP client launches —
--- the settings files into the environment, as `memo` sources them: the project's
--- .luamemorc over ~/.luamemorc. A variable already set wins: the client's config
--- passes its own (calibrate writes the database's full path there).
--- Returns { MEMO_X = "project" | "user" } for the variables it set.
function M.load_files(project_dir)
    local files = M.files(project_dir)
    if files.untrusted then
        io.stderr:write("[luamemo] ", M.untrusted_message(files.paths.project, files.untrusted), "\n")
    end
    if files.user_only then
        io.stderr:write("[luamemo] ", M.user_only_message(files.paths.project, files.user_only), "\n")
    end
    local ffi = require("luamemo.native.loader").ffi
    pcall(ffi.cdef, "int setenv(const char *name, const char *value, int overwrite);")
    local set = {}
    for _, which in ipairs({ "project", "user" }) do
        for k, v in pairs(files[which]) do
            local have = os.getenv(k)
            if (have == nil or have == "") and v ~= "" then
                ffi.C.setenv(k, v, 1)
                set[k] = which
            end
        end
    end
    return set
end

--- Every setting's effective value and where it came from: "project" / "user" (that
--- file holds the value in force), "environment", or "default". cfg is the config in
--- force (settings without a config key are read with getenv); files from M.files.
function M.effective(cfg, files, getenv)
    files, getenv = files or {}, getenv or os.getenv
    local out = {}
    for _, e in ipairs(L) do
        local v
        if e.key then v = cfg[e.key] else
            local raw = getenv(e.env)
            if raw ~= nil and raw ~= "" then v = M.parse(e, raw) end
        end
        local shown = M.format(e, v)
        local function holds(file)
            if not file then return false end
            local t = file[e.env]
            for _, a in ipairs(e.aliases or {}) do t = t or file[a] end
            if t == nil or t == "" then return false end
            local pv = M.parse(e, t)
            return pv ~= nil and M.format(e, pv) == shown
        end
        local source
        if v == nil then
            source, v = "default", M.implied(e, cfg)
        elseif holds(files.project) then source = "project"
        elseif holds(files.user) then source = "user"
        elseif shown == M.format(e, M.implied(e, cfg)) then source = "default"
        else source = "environment" end
        out[#out + 1] = { entry = e, value = v, source = source }
    end
    return out
end

--- The settings in force, for display: { { name, value, source, group }, … } — value is
--- the shown text (a credential masked; absent when unset). files: M.files() by default.
function M.view(cfg, files, getenv)
    local out = {}
    for _, r in ipairs(M.effective(cfg, files or M.files(), getenv)) do
        out[#out + 1] = { name = r.entry.env, value = M.show(r.entry, r.value), source = r.source,
                          group = r.entry.group }
    end
    return out
end

return M
