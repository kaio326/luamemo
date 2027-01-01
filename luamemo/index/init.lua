-- luamemo.index
-- Orchestrator for the codebase indexation pipeline.
-- Requires configure(config) to be called (done by luamemo.init.setup()).
-- Soft-errors on all API calls if not configured.

local walker   = require("luamemo.index.walker")
local parser   = require("luamemo.index.parser")
local checksum = require("luamemo.index.checksum")
local resolver = require("luamemo.index.resolver")
local digester = require("luamemo.index.digester")
local format   = require("luamemo.index.format")
local ctags    = require("luamemo.index.ctags")

local M = {}

-- Walk excludes used when the caller passes none. The CLI's --exclude adds to
-- these; a library caller's opts.exclude_patterns replaces them. Credential
-- files are skipped by the walker regardless (see walker.is_secret).
-- (".git/", not ".git": a pattern holds anywhere in a path, and .github is the project's own.)
M.DEFAULT_EXCLUDES = { ".git/", "vendor/", "node_modules/" }

-- What a file's rows look like, kept in its file row (metadata.map). Raise it whenever the same file would give other
-- rows (a parser, a row's text or metadata): the next update then goes over every file once more, and embeds only the
-- rows whose text changed.
-- 2: import rows have a `path` like every row of a file, no vector, and no line number in their text.
local MAP_VERSION = 2

local cfg = nil  -- set by configure()

-- Lazy store reference to avoid circular dep at load time.
local function _store()
    return require("luamemo.store")
end

local function _ready()
    if not cfg then return nil, "index: not configured (call setup() first)" end
    return true
end

-- ---------------------------------------------------------------------------
-- configure  — called from luamemo.init.setup()
-- ---------------------------------------------------------------------------
function M.configure(config)
    cfg = config
end

-- ---------------------------------------------------------------------------
-- Internal helpers
-- ---------------------------------------------------------------------------

--- A memory scope's project: "repo:luamemo" → "luamemo" (none → "default").
function M.project_of(scope)
    local p = type(scope) == "string" and scope:gsub("^%a+:", "") or ""
    return p ~= "" and p or "default"
end

--- The code map's scope: opts.scope, else codeindex:<project> — opts.project, else the
--- project's own scope (MEMO_SCOPE) without its prefix. One rule for memo index, the MCP
--- index_* tools, the brief and org proposals: each had its own, and `memo index ingest`
--- built codeindex:default while the brief and the tools looked in codeindex:<project> —
--- following the brief's "build with: memo index ingest" changed nothing.
function M.scope_for(opts)
    opts = opts or {}
    if type(opts.scope) == "string" and opts.scope ~= "" then return opts.scope end
    local project = opts.project
    if type(project) ~= "string" or project == "" then project = M.project_of(os.getenv("MEMO_SCOPE")) end
    return "codeindex:" .. project
end
local _scope = M.scope_for

-- Dotted module name for a symbol, derived from its file path.
-- "luamemo/store.lua" → "luamemo.store". Falls back to project, then "?".
-- This is the real public identifier; the parser's sym.module is only the
-- local table variable ("M"), which is meaningless outside the file.
local function _symbol_module(sym, project)
    local mod = sym.path and resolver.path_to_module(sym.path) or nil
    return mod or project or "?"
end

-- Build the embeddable body string for a symbol row.
-- `qualified` is the fully-qualified name ("luamemo.store.write"); when given
-- it replaces the as-written name ("M.write") so the embedding text carries the
-- real module path instead of the local table variable.
local function _symbol_body(sym, qualified)
    local doc = (sym.docstring and sym.docstring ~= "") and (sym.docstring .. " — ") or ""
    local args_hint = ""
    if sym.arity and sym.arity > 0 then
        args_hint = "(" .. sym.arity .. (sym.vararg and "+" or "") .. " args)"
    elseif sym.vararg then
        args_hint = "(...)"
    end
    return doc .. sym.symbol_type .. " " .. (qualified or sym.full_name or sym.name) .. args_hint
end

-- Build the searchable body string for a file row.
-- Enriched so lexical search actually hits: besides the path (Postgres FTS took
-- "src/payments/refund.lua" as ONE token; FTS5 splits it, and the extra words keep
-- the ranking the benchmarks measured), we also emit the split path words
-- ("src payments refund") and the names of the symbols the file defines
-- ("defines: processRefund, issueChargeback") as separate tokens. This is what
-- lets a query like "refund payments" or "the file that defines write_many"
-- match the file row — important because file rows are stored FTS-only (no
-- vector) by default.
local function _file_body(rel_path, first_line, symbols)
    local parts = { rel_path }
    if first_line and first_line ~= "" then parts[#parts + 1] = first_line end

    -- Split path into word tokens (drop the extension and separators).
    local base = rel_path:gsub("%.[%w_]+$", "")
    local words = base:gsub("[/\\%.%-_]", " "):gsub("%s+", " "):gsub("^%s+", ""):gsub("%s+$", "")
    if words ~= "" and words ~= rel_path then parts[#parts + 1] = words end

    -- Up to 15 defined symbol names, exported first.
    if symbols and #symbols > 0 then
        local names, seen = {}, {}
        local function collect(want_exported)
            for _, s in ipairs(symbols) do
                local nm = s.name
                if nm and not seen[nm] and (s.exported == want_exported) then
                    seen[nm] = true
                    names[#names + 1] = nm
                    if #names >= 15 then return end
                end
            end
        end
        collect(true)
        if #names < 15 then collect(false) end
        if #names > 0 then
            parts[#parts + 1] = "defines: " .. table.concat(names, ", ")
        end
    end

    return table.concat(parts, " — ")
end

-- Extract the first meaningful line from source (skip blank + comment lines).
local function _first_meaningful_line(src)
    for raw_line in (src .. "\n"):gmatch("([^\n]*)\n") do
        local line = raw_line:match("^%s*(.-)%s*$")
        if line ~= "" and not line:match("^%-%-") then
            return require("luamemo.util").cut_utf8(line, 120)
        end
    end
    return nil
end

-- Convert a symbol table from parser into a store row table.
local function _symbol_to_row(sym, scope, project)
    local mod  = _symbol_module(sym, project)
    local qual = mod .. "." .. (sym.name or sym.full_name or "?")
    return {
        scope      = scope,
        kind       = "symbol",
        title      = qual,
        body       = _symbol_body(sym, qual),
        importance = sym.exported and 1.5 or 0.8,
        tier       = 1,
        tags       = { sym.symbol_type, sym.path and sym.path:match("[^/\\]+$") or "" },
        metadata   = {
            path        = sym.path,
            line        = sym.line,
            symbol_type = sym.symbol_type,
            module      = mod,             -- dotted module name (not the local var "M")
            source_name = sym.full_name,   -- as written in source, e.g. "M.write"
            arity       = sym.arity,
            vararg      = sym.vararg and true or false,
            exported    = sym.exported and true or false,
        },
    }
end

-- Make the KG facts of a file's module say what its import rows say: "requires" (subject = the module) and "required_by"
-- (object = the module), one each per module of the project it imports. Several files can be one module (pkg.lua and
-- pkg/init.lua): its facts are all of theirs. Only languages whose imports resolve (Lua today) have any.
-- → true | nil, err
local function _sync_facts(scope, rel)
    local module = resolver.has_resolver(rel) and resolver.path_to_module(rel)
    if not module then return true end
    local db, kg = require("luamemo.db"), require("luamemo.kg")
    local in_paths, paths_json = db.in_list(resolver.same_module(rel))
    local required, err = db.query("SELECT DISTINCT json_extract(metadata, '$.to_module') AS module FROM lm_memories "
        .. "WHERE scope = ? AND kind = 'dependency' AND json_extract(metadata, '$.path') IN " .. in_paths
        .. " AND json_extract(metadata, '$.resolved_path') IS NOT NULL", scope, paths_json)
    if not required then return nil, err end
    local ok, terr = db.transaction(function()
        -- "required_by" first, by way of the "requires" facts that mirror them: there is an index on the subject, none on
        -- the object (looking for that reads every fact of the scope, for each file). "+scope": or SQLite takes the scope's
        -- index all the same.
        local n, derr = db.run("DELETE FROM lm_kg_facts WHERE +scope = ? AND predicate = 'required_by' AND object = ? "
            .. "AND subject IN (SELECT object FROM lm_kg_facts WHERE +scope = ? AND predicate = 'requires' AND subject = ?)",
            scope, module, scope, module)
        if n then
            n, derr = db.run("DELETE FROM lm_kg_facts WHERE scope = ? AND predicate = 'requires' AND subject = ?", scope, module)
        end
        if not n then error(derr, 0) end
        for _, r in ipairs(required) do
            for _, fact in ipairs({ { module, "requires", r.module }, { r.module, "required_by", module } }) do
                local row, ferr = kg.assert_fact({ scope = scope, subject = fact[1], predicate = fact[2], object = fact[3] })
                if not row then error(ferr, 0) end
            end
        end
    end)
    if not ok then return nil, "facts: " .. tostring(terr) end
    return true
end

-- Remove a file from the map: its rows and its KG facts, or nothing. → how many rows | nil, err
local function _remove_file(scope, rel)
    local ok, n = require("luamemo.db").transaction(function()
        local rows, derr = _store().delete_where({ scope = scope, metadata_filter = { path = rel } })
        if not rows then error(derr, 0) end
        local synced, ferr = _sync_facts(scope, rel)
        if not synced then error(ferr, 0) end
        return rows
    end)
    if not ok then return nil, n end
    return n
end

-- Import rows of a map from before MAP_VERSION 2 name their file as `from_path` only, so nothing that works by file
-- finds them (an update left every one behind). They go; each file writes its own again. → true | nil, err
local function _remove_old_imports(scope)
    local ok, err = require("luamemo.federation.policy").check_mutation(scope, 1)
    if not ok then return nil, err end
    local n, derr = require("luamemo.db").run("DELETE FROM lm_memories WHERE scope = ? AND kind = 'dependency' "
        .. "AND json_extract(metadata, '$.path') IS NULL", scope)
    if not n then return nil, derr end
    return true
end

-- One process at a time changes a database's code maps (an flock beside it): two updates would both write the rows of a
-- changed file. wait_s: how long to wait for the lock (nil: until it is free; on_wait() is called once if it is not).
-- → fn's results | nil, M.BUSY, or why there can be no lock
M.BUSY = "another process is updating the code map"
local function _locked(wait_s, on_wait, fn, ...)
    local had, res, err = require("luamemo.filelock").run(require("luamemo.db").sibling(".index.lock"), wait_s, on_wait, fn, ...)
    if not had then return nil, res or M.BUSY end
    return res, err
end

-- What is kept about a map in lm_meta, as JSON under "index_<what>:<scope>":
--   run      = how it was made: its directory and the walk's options (_record_run)
--   updated  = when an update without a time budget (memo index update, memo index refresh) last ended (epoch seconds);
--              a read's refresh does not write it
--   binaries = the walk's info.binaries: the files not to be opened again
local META = { "run", "updated", "binaries" }
local function _meta_key(scope, what) return "index_" .. what .. ":" .. scope end

local function _meta(scope, what)
    local raw = require("luamemo.db").meta(_meta_key(scope, what))
    return type(raw) == "string" and require("luamemo.json").decode(raw) or nil
end
local function _set_meta(scope, what, value)
    local db = require("luamemo.db")
    return db.set_meta(_meta_key(scope, what), db.json(value))
end
local function _forget_meta(scope, what) return require("luamemo.db").forget_meta(_meta_key(scope, what)) end

-- A refresh goes by the recorded run, and by nothing else: the directory a server runs in can be another project's, and
-- default options would widen a map made with --extensions.
local RECORDED = { "project", "extensions", "exclude_patterns", "respect_gitignore", "max_file_bytes", "symbols",
                   "file_row_embeddings", "use_ctags" }

-- The directory a map was made from, and how → { root, needs_git, the options } | { root, mixed = true } (by no one run:
-- _record_run) | nil
local function _record(scope)
    local rec = _meta(scope, "run")
    return type(rec) == "table" and type(rec.root) == "string" and rec or nil
end

-- The run a refresh goes by → { root, needs_git, the options } | nil
local function _recorded_run(scope)
    local rec = _record(scope)
    if not rec or rec.mixed then return nil end
    -- (up to 0.5.4 the defaults had ".git", which left .github out too; a map made with --exclude has them written down)
    for i, p in ipairs(rec.exclude_patterns or {}) do if p == ".git" then rec.exclude_patterns[i] = ".git/" end end
    return rec
end

-- May this run change the map? Not when it was made from another directory that is still there: an update would drop that
-- project's files, an ingest mix the two (two projects can share a MEMO_SCOPE, and so a map's name). A directory that is
-- gone has moved, and so has one that is a link to this one by now. A map of an earlier luamemo has no record: nothing to
-- go by. → true | nil, err
local function _own_map(scope, root)
    local rec, util = _record(scope), require("luamemo.util")
    -- ("/": nil unless it is a directory)
    local there = rec and util.canonical(rec.root .. "/")
    local here = there and util.canonical(root .. "/")
    if not here or here == there then return true end
    -- (into a command to copy: only a name the shell reads as it is, and not the one refused here)
    local name = here:match("/([%w._-]+)$")
    if not name or "codeindex:" .. name == scope then name = "NAME" end
    return nil, ("%s is the map of %s, not of %s. For a map of its own: --scope codeindex:%s; to make this map from here "
        .. "instead: memo index update --replace --scope %s"):format(scope, there, here, name,
        scope:find("^[%w:._-]+$") and scope or util.shell_quote(scope))
end

-- whole: false when the map holds files this run did not list. It is then recorded only over a record that says the same
-- (an ingest once more, of a tree some files are gone from); otherwise no one run describes the map, and only its directory
-- is kept (_own_map). A map without a record gets none then: its other files can be another directory's.
-- → true | nil, err
local function _record_run(scope, root, opts, by_git, whole)
    local rec = { root = require("luamemo.util").canonical(root), needs_git = by_git or nil }
    if not rec.root then return nil, "no such directory: " .. tostring(root) end
    for _, k in ipairs(RECORDED) do rec[k] = opts[k] end
    if not whole and not require("luamemo.util").same_value(rec, _recorded_run(scope)) then
        if not _record(scope) then return true end
        rec = { root = rec.root, mixed = true }
    end
    return _set_meta(scope, "run", rec)
end

-- The files of a project by an ingest's options (every text file by default). known, binaries: the walker's.
-- → walker.walk's results
local function _walk(root, opts, known, binaries)
    return walker.walk(root, {
        extensions        = opts.extensions or "*",
        exclude_patterns  = opts.exclude_patterns or M.DEFAULT_EXCLUDES,
        respect_gitignore = opts.respect_gitignore,
        needs_git         = opts.recorded and opts.needs_git,
        max_file_bytes    = opts.max_file_bytes,
        warn_fn           = opts.warn_fn,
        known             = known,
        binaries          = binaries,
    })
end

-- Of a walk's files, the ones that can hold the rules of a subfolder (luamemo.rules) → paths | nil: the walk did not list
-- every such file there is (opts: its options)
local function _rule_files(files, opts)
    local exts = opts.extensions
    if opts.select_files or (type(exts) == "table" and not exts.md) then return nil end
    local is_nested, out = require("luamemo.rules").is_nested, {}
    for _, fe in ipairs(files) do if is_nested(fe.rel) then out[#out + 1] = fe.rel end end
    return out
end

-- The same, looked for with a walk of its own: as the map of this directory was made (the defaults when it has none), so
-- that both find the same files. root: canonical; opts: scope | project → paths | nil, err
function M.rule_files(root, opts)
    local rec = _recorded_run(_scope(opts))
    local how = rec and rec.root == root and rec or {}
    local walk = { extensions = { md = true }, exclude_patterns = how.exclude_patterns, respect_gitignore = how.respect_gitignore }
    local files, err = _walk(root, walk)
    if not files then return nil, err end
    return _rule_files(files, walk)
end

-- Every path the map has rows for (a new file that failed half-way has no file row yet) → { { path }, … } | nil, err
local function _mapped_paths(scope)
    return require("luamemo.db").query("SELECT DISTINCT json_extract(metadata, '$.path') AS path FROM lm_memories "
        .. "WHERE scope = ? AND json_extract(metadata, '$.path') IS NOT NULL", scope)
end

-- What ingest and update hand to _ingest_file, from their options.
--   scope, project; root: the project's directory (imports are resolved in it)
--   want_symbols: false → only the file row (whole-repo file index mode). Symbols are also skipped when no language
--     parser handles the extension.
--   embed_file_rows: true → file rows get a vector too (default: found by their words only).
--   use_ctags: false → no universal-ctags for the code languages without a native parser (without ctags: a silent no-op).
--   form: what these make of a file's rows, as text (nil: the defaults). It is kept in the file row: under another form an
--     unchanged file is gone over all the same.
local function _run_of(root, opts)
    local scope = _scope(opts)
    local default_project = scope:match("^codeindex:(.+)$") or "default"
    local run = {
        scope           = scope,
        project         = opts.project or default_project,
        root            = root,
        want_symbols    = opts.symbols ~= false,
        embed_file_rows = opts.file_row_embeddings == true,
        use_ctags       = opts.use_ctags ~= false,
    }
    local form = {}
    if not run.want_symbols then form[#form + 1] = "no-symbols" end
    if run.embed_file_rows then form[#form + 1] = "embed-file-rows" end
    if not run.use_ctags then form[#form + 1] = "no-ctags" end
    if run.project ~= default_project then form[#form + 1] = "project " .. run.project end
    run.form = #form > 0 and table.concat(form, ", ") or nil
    return run
end

-- Make a file's rows and KG facts say what the file holds now. A row whose text is still right keeps its vector (code
-- that only moved gets its new line numbers written, store.sync_where). The file row, with the checksum that lets the
-- next update skip the file, is written last: a file that failed half-way is taken up again.
-- run: _run_of's; run.deadline: when embedding stops (epoch seconds; the err is then store.OUT_OF_TIME).
-- preloaded: optional { src, cksum } already read by the caller (update path),
--   reused to avoid a second full read + rehash of the same file; and/or { ctags }
--   — the file's ctags result, which ingest gets for many files at once.
-- Returns: its symbols, its imports, err
local function _ingest_file(file_entry, run, preloaded)
    local st     = _store()
    local path   = file_entry.path
    local rel    = file_entry.rel
    local scope  = run.scope

    -- Source + checksum: reuse the caller's read when supplied, else read disk.
    local src, cksum
    if preloaded and preloaded.src then
        src, cksum = preloaded.src, preloaded.cksum
    else
        local f, ferr = io.open(path, "r")
        if not f then return 0, 0, "open: " .. tostring(ferr) end
        src = f:read("*a")
        f:close()
    end
    cksum = cksum or checksum.source(src)
    local lines_count = 0
    for _ in (src .. "\n"):gmatch("[^\n]*\n") do lines_count = lines_count + 1 end

    -- Symbol extraction. Merge policy:
    --   1. Native pure-Lua parser wins (lua/py/js/ts) — it also gives docstrings
    --      + import edges, which ctags does not.
    --   2. Otherwise, if enabled and available, universal-ctags fills the gap for
    --      other code languages (go/rust/ruby/java/c/…) — symbols only.
    --   3. Otherwise the file still gets a `file` row, but no symbols.
    local parse_result = { symbols = {}, requires = {} }
    if run.want_symbols then
        if parser.has_parser(rel) then
            parse_result = parser.parse_source(src, rel)
        elseif run.use_ctags and ctags.handles(rel) then
            parse_result = (preloaded and preloaded.ctags) or ctags.parse_file(path, rel)
        end
    end

    -- Symbol rows.
    local symbols = {}
    for _, sym in ipairs(parse_result.symbols) do
        symbols[#symbols + 1] = _symbol_to_row(sym, scope, run.project)
    end

    -- Dependency (import) rows, found by their words only: a path and a module name. The ones that resolve to a file of
    -- the project are KG facts too.
    local imports = {}
    for _, req in ipairs(parse_result.requires) do
        imports[#imports + 1] = {
            scope      = scope,
            kind       = "dependency",
            title      = rel .. " → " .. req.module,
            -- The words people ask with: a search by words needs every word of the question in the row. Without them
            -- "which files require X" found nothing; with them the first answer is right, where a vector gave 45 %
            -- (45 modules of this repository, 2026-12-24). The path is in the title only: twice, it outweighs the module.
            body       = ("file requires (imports, uses, depends on) module %s"):format(req.module),
            importance = 0.2,
            tier       = 0,
            no_embed   = true,
            metadata   = {
                path          = rel,
                to_module     = req.module,
                resolved_path = run.root and resolver.resolve(req.module, run.root) or nil,
                line          = req.line,
            },
        }
    end

    -- File row. FTS-only by default (no_embed) — file lookups are lexical
    -- (path + symbol names), so we skip the embed call unless the caller opts
    -- back in via embed_file_rows. Body is enriched with split path words +
    -- defined symbol names so lexical search actually hits.
    local file_row = {
        scope      = scope,
        kind       = "file",
        title      = rel,
        body       = _file_body(rel, _first_meaningful_line(src), parse_result.symbols),
        importance = 0.3,
        tier       = 1,
        no_embed   = (not run.embed_file_rows) or nil,
        metadata   = {
            path         = rel,
            checksum     = cksum,
            stamp        = file_entry.stamp,   -- (the walker's: the next update skips the file while it holds)
            map          = MAP_VERSION,
            form         = run.form,
            lines        = lines_count,
            last_indexed = os.time(),
        },
    }

    local function sync(kind, rows)
        return st.sync_where({ scope = scope, kind = kind, metadata_filter = { path = rel } }, rows, run.deadline)
    end
    local done, serr = sync("symbol", symbols)
    if not done then return 0, 0, serr end
    done, serr = sync("dependency", imports)
    if not done then return 0, 0, serr end

    done, serr = _sync_facts(scope, rel)
    if not done then return 0, 0, serr end
    done, serr = sync("file", { file_row })
    if not done then return 0, 0, serr end
    return #symbols, #imports, nil
end

-- New or deleted files change what the files that import them resolve to, though those did not change: take the checksum
-- off the file rows of the ones whose import rows are no longer right, so that an update goes over them again — this one,
-- or the next should it be cut short. (Only those: a new file that can't be indexed is new at every update.)
-- → the files it did this to | nil, err
local function _importers_due(run, rels)
    local scope, now, some = run.scope, {}, false   -- now: module → the file it resolves to today, or false
    local function add(base)
        local module = base:gsub("/", ".")
        now[module], some = resolver.resolve(module, run.root) or false, true
    end
    for _, rel in ipairs(rels) do
        local base = resolver.has_resolver(rel) and rel:match("^(.*)%.[%w_]+$")
        if base then
            add(base)
            local package = base:match("^(.+)/init$")
            if package then add(package) end
        end
    end
    if not some then return {} end
    local ok, perr = require("luamemo.federation.policy").check_mutation(scope, 1)
    if not ok then return nil, perr end
    local db = require("luamemo.db")
    -- (MATERIALIZED: a table SQLite can index; json_each itself would be read through again for every import row)
    local rows, err = db.query("WITH now(module, file) AS MATERIALIZED (SELECT key, value FROM json_each(?)) "
        .. "UPDATE lm_memories SET metadata = json_remove(metadata, '$.checksum', '$.stamp') "
        .. "WHERE scope = ? AND kind = 'file' AND json_extract(metadata, '$.path') IN ("
        .. "SELECT json_extract(d.metadata, '$.path') FROM lm_memories d JOIN now "
        .. "ON now.module = json_extract(d.metadata, '$.to_module') WHERE d.scope = ? AND d.kind = 'dependency' "
        .. "AND coalesce(json_extract(d.metadata, '$.resolved_path'), 0) IS NOT now.file) "
        .. "RETURNING json_extract(metadata, '$.path') AS path", db.json(now), scope, scope)
    if not rows then return nil, err end
    local paths = {}
    for i, r in ipairs(rows) do paths[i] = r.path end
    return paths
end

-- Do a file's symbols come from ctags (a code language without a native parser)? It is given many files at once: a run
-- per file costs a process start each.
local function _wants_ctags(run, rel)
    return run.want_symbols and run.use_ctags and not parser.has_parser(rel) and ctags.handles(rel)
end

-- ---------------------------------------------------------------------------
-- Public API
-- ---------------------------------------------------------------------------

-- ingest(root, opts)
-- Full codebase ingest. By default indexes EVERY text file under root (one
-- `file` row each) and extracts symbols for languages with a parser. Over a map that is already there, every file is read
-- again and the rows whose text is still right keep their vectors (another embedding model: memo reembed).
--
-- COST NOTE: file rows are FTS-only by default (no embed call) — their lookup
-- is lexical (path words + defined symbol names), so they cost nothing to embed;
-- dependency rows are always so. Only symbol/diff rows are embedded. To further bound cost, narrow
-- with `extensions = { lua=true, ... }` or set `symbols=false` (file-index only).
-- Set `file_row_embeddings=true` to also embed file rows (rarely needed).
--
-- opts:
--   scope               = "codeindex:myproject"   (overrides project)
--   project             = "myproject"             (used if scope not given)
--   extensions          = { lua=true, ... } | "*" (default "*" — whole-repo)
--   symbols             = bool  (default true; false = file-level index only)
--   file_row_embeddings = bool  (default false; true = embed file rows too)
--   exclude_patterns    = { ".git/", "vendor/", ... }  (replaces M.DEFAULT_EXCLUDES)
--   respect_gitignore   = bool  (default true; skip gitignored files in a git work tree)
--   max_file_bytes   = number
--   dry_run          = bool  (walk + parse but do not write)
--   progress_fn      = function(rel, syms_written, files_done, files_total)
--   on_wait          = function()  (called when another process is changing a map: this one waits for it)
local function _ingest(root, opts)
    local run  = _run_of(root, opts)
    local scope = run.scope
    local own, oerr = _own_map(scope, root)
    if not own then return nil, "ingest: " .. oerr end

    local files, werr, info = _walk(root, opts)
    if not files then return nil, "ingest: walker failed: " .. tostring(werr) end
    -- opts.select_files(files) → the files to ingest (a sample of a huge tree: the benchmark
    -- corpus bounds each project's size with it).
    if type(opts.select_files) == "function" then files = opts.select_files(files) or files end

    local total_syms, total_reqs, total_files = 0, 0, #files
    local errors = {}
    if not opts.dry_run then
        local cleaned, cerr = _remove_old_imports(scope)
        if not cleaned then return nil, "ingest: " .. tostring(cerr) end
        -- An ingest adds to a map. One that also holds files of another directory or of other options was not made by
        -- this run alone, and refreshing it by this run would drop them. (Nor is a sample of a tree refreshed whole.)
        local whole, listed = type(opts.select_files) ~= "function", {}
        for _, fe in ipairs(files) do listed[fe.rel] = true end
        local mapped, merr = _mapped_paths(scope)
        if not mapped then return nil, "ingest: could not read the stored files: " .. tostring(merr) end
        for _, row in ipairs(mapped) do whole = whole and listed[row.path] == true end
        local noted, nerr = _record_run(scope, root, opts, info.by_git, whole)
        if not noted then return nil, "ingest: " .. tostring(nerr) end
    end

    local for_ctags = {}
    for _, fe in ipairs(files) do
        if not opts.dry_run and _wants_ctags(run, fe.rel) then for_ctags[#for_ctags + 1] = fe end
    end
    local by_ctags = ctags.parse_files(for_ctags)

    for i, file_entry in ipairs(files) do
        if not opts.dry_run then
            local pre = by_ctags[file_entry.path] and { ctags = by_ctags[file_entry.path] } or nil
            local syms, reqs, ferr = _ingest_file(file_entry, run, pre)
            if ferr then
                errors[#errors + 1] = file_entry.rel .. ": " .. ferr
            else
                total_syms = total_syms + syms
                total_reqs = total_reqs + reqs
            end
        end
        if opts.progress_fn then
            opts.progress_fn(file_entry.rel, total_syms, i, total_files)
        end
    end

    return {
        files   = total_files,
        symbols = total_syms,
        requires = total_reqs,
        errors  = errors,
        scope   = scope,
        dry_run = opts.dry_run and true or false,
        rule_files = _rule_files(files, opts),
    }
end

-- Run _ingest or _update for a caller: configured, and under the lock (a dry run changes nothing).
local function _run_locked(fn, root, opts)
    local ok, err = _ready()
    if not ok then return nil, err end
    opts = opts or {}
    if opts.dry_run then return fn(root, opts) end
    return _locked(nil, opts.on_wait, fn, root, opts)
end

-- An ingest or an update, and with it the project's rules (luamemo.rules_sync; result.rules: its state). Not of a sample
-- (select_files), nor with opts.rules = false.
local function _run_with_rules(fn, root, opts)
    opts = opts or {}
    local res, err = _run_locked(fn, root, opts)
    if not res or opts.dry_run or opts.select_files or opts.rules == false then return res, err end
    local rules_sync = require("luamemo.rules_sync")
    local state, why = rules_sync.start(root, { scope = res.scope, nested = res.rule_files, on_wait = opts.on_wait })
    if not state and why ~= rules_sync.OFF then res.errors[#res.errors + 1] = "rules: " .. tostring(why) end
    res.rules = state
    return res
end

function M.ingest(root, opts) return _run_with_rules(_ingest, root, opts) end

local function _out_of_time(run) return run.deadline ~= nil and require("luamemo.util").now_s() >= run.deadline end

-- What a map holds of its files → { files = { [path] = { id, cksum } } the file rows, known = { [path] = stamp | false }
-- every path it has rows for, paths = the same as a list, older = are there rows of another MAP_VERSION } | nil, err
-- cksum and stamp: only what still spares a file from being gone over (not of another MAP_VERSION, nor of another form than
-- this run's, _run_of).
local function _stored_files(scope, form)
    local rows, err = require("luamemo.db").query("SELECT id, json_extract(metadata, '$.path') AS path, "
        .. "json_extract(metadata, '$.checksum') AS cksum, json_extract(metadata, '$.stamp') AS stamp, "
        .. "json_extract(metadata, '$.map') AS map, json_extract(metadata, '$.form') AS form "
        .. "FROM lm_memories WHERE scope = ? AND kind = 'file'", scope)
    if not rows then return nil, err end
    local mapped, merr = _mapped_paths(scope)
    if not mapped then return nil, merr end
    local stored = { files = {}, known = {}, paths = {}, older = false }
    for i, row in ipairs(mapped) do stored.paths[i], stored.known[row.path] = row.path, false end
    for _, row in ipairs(rows) do
        if row.path then
            stored.older = stored.older or row.map ~= MAP_VERSION
            local as_now = row.map == MAP_VERSION and row.form == form
            stored.files[row.path] = { id = row.id, cksum = as_now and row.cksum or nil }
            stored.known[row.path] = as_now and row.cksum and row.stamp or false
        end
    end
    return stored
end

-- An update's files that are gone from the disk: their rows and facts go. Files that came or went also send the files that
-- import them round again. stored: _stored_files'; res: the update's result, added to. → true | nil, err
local function _came_and_gone(run, files, stored, res)
    local current, changes = {}, {}
    for _, fe in ipairs(files) do current[fe.rel] = fe end
    for _, path in ipairs(stored.paths) do
        if not current[path] then changes[#changes + 1] = path end
    end
    local gone = #changes
    for _, fe in ipairs(files) do
        if not stored.files[fe.rel] then changes[#changes + 1] = fe.rel end
    end
    local due, err = _importers_due(run, changes)
    if not due then return nil, "could not look up the importers: " .. tostring(err) end
    for _, path in ipairs(due) do   -- (its checksum is off in the database; off here too, or this update skips it)
        if stored.files[path] then stored.files[path].cksum = nil end
        if current[path] then current[path].unchanged = false end
    end
    for g = 1, gone do
        if _out_of_time(run) then res.left = res.left + gone - g + 1; break end
        local n, derr = _remove_file(run.scope, changes[g])
        if n then res.deleted = res.deleted + n
        else res.errors[#res.errors + 1] = changes[g] .. ": " .. tostring(derr) end
    end
    return true
end

-- How many changed files an update gathers for one run of ctags. (Few: a budget must not be spent on comparing files
-- before the first of them is indexed.)
local UPDATE_BATCH = 20

-- Go over an update's files: skip the unchanged ones, compare the others, index the ones whose content changed.
-- → { { id, cksum, stamp }, … } the files whose content is the same under another stamp
local function _update_files(run, files, stored, opts, res)
    local restamp, for_ctags, seen = {}, {}, 0
    local OUT_OF_TIME = _store().OUT_OF_TIME
    local function progress(rel)
        seen = seen + 1
        if opts.progress_fn then opts.progress_fn(rel, res.symbols, seen, #files) end
    end
    -- c: { entry (the walker's), path, rel, src, cksum }
    local function index_one(c, ctags_result)
        local syms, reqs, err = 0, 0, OUT_OF_TIME
        if not _out_of_time(run) then
            syms, reqs, err = _ingest_file(c.entry, run, { src = c.src, cksum = c.cksum, ctags = ctags_result })
        end
        if err == OUT_OF_TIME then
            res.left = res.left + 1
        elseif err then
            res.errors[#res.errors + 1] = c.rel .. ": " .. err
        else
            res.symbols, res.requires = res.symbols + syms, res.requires + reqs
        end
        progress(c.rel)
    end
    local function index_batch()
        local by_ctags = _out_of_time(run) and {} or ctags.parse_files(for_ctags)
        for _, c in ipairs(for_ctags) do index_one(c, by_ctags[c.path]) end
        for_ctags = {}
    end
    -- Is it indexed as it is now? If not, it is indexed: at once, or with the next batch.
    local function compare(fe)
        local f, ferr = io.open(fe.path, "r")
        if not f then
            res.errors[#res.errors + 1] = fe.rel .. ": open: " .. tostring(ferr)
            return progress(fe.rel)
        end
        local src = f:read("*a")
        f:close()
        local cksum, before = checksum.source(src), stored.files[fe.rel]
        if not before or before.cksum ~= cksum then
            local c = { entry = fe, path = fe.path, rel = fe.rel, src = src, cksum = cksum }
            if not _wants_ctags(run, fe.rel) then return index_one(c) end
            for_ctags[#for_ctags + 1] = c
            if #for_ctags == UPDATE_BATCH or fe.rel == opts.first then index_batch() end
            return
        end
        res.skipped = res.skipped + 1
        if fe.stamp then restamp[#restamp + 1] = { id = before.id, cksum = cksum, stamp = fe.stamp } end
        progress(fe.rel)
    end
    for _, fe in ipairs(files) do
        if not fe.unchanged and not opts.dry_run and not _out_of_time(run) then
            compare(fe)
        else
            if fe.unchanged then res.skipped = res.skipped + 1
            elseif not opts.dry_run then res.left = res.left + 1 end
            progress(fe.rel)
        end
    end
    index_batch()
    return restamp
end

-- Write new stamps, in one statement. A row rewritten since it was read is left as it is. → true | nil, err
local function _write_stamps(scope, restamp)
    if #restamp == 0 then return true end
    local ok, err = require("luamemo.federation.policy").check_mutation(scope, 1)
    if not ok then return nil, err end
    local db = require("luamemo.db")
    return db.run("UPDATE lm_memories SET metadata = json_set(metadata, '$.stamp', j.stamp) FROM ("
        .. "SELECT json_extract(value, '$.id') AS id, json_extract(value, '$.cksum') AS cksum, "
        .. "json_extract(value, '$.stamp') AS stamp FROM json_each(?)) AS j "
        .. "WHERE lm_memories.id = j.id AND json_extract(lm_memories.metadata, '$.checksum') = j.cksum",
        db.json(restamp))
end

-- update(root, opts)
-- Incremental update: only processes MODIFIED, NEW, and DELETED files.
-- An UNCHANGED file — the stamp (size and times, see walker.walk) its row holds — is not opened. A file with another
-- stamp, or none, is read and its checksum compared; the same content (a `touch`, a checkout, a row from before the
-- stamps) only gets its new stamp written. Of a changed file, only the rows whose text changed are embedded (_ingest_file).
-- Also gone over: files that import a new or deleted file, and files whose rows are of another MAP_VERSION or were made with
-- other options (_run_of's form).
-- DELETED files (in store but not on disk) have all rows and KG facts removed. No files at all is an error, not an empty
-- project: an unmounted directory, or a mistyped --extensions, would clear the map (M.invalidate does that).
-- Same opts as ingest(), and:
--   replace  = true         also when the map was made from another directory (_own_map)
-- and M.refresh's:
--   recorded = true         root and opts are the map's own record (_recorded_run)
--   budget_s = number       stop after this long, counted from the end of the walk
--   first    = "rel/path"   the file to begin with
-- Returns: { files, symbols, requires, deleted, skipped, left, errors, scope, dry_run, rule_files, deadline }
--   left: how many files the budget left for later (new, deleted, or not known to be unchanged)
--   deadline: when the budget ends (util.now_s) | nil
local function _update(root, opts)
    local run  = _run_of(root, opts)
    local scope = run.scope
    local own, oerr = opts.replace, nil
    if not own then own, oerr = _own_map(scope, root) end
    if not own then return nil, "update: " .. oerr end
    local stored, serr = _stored_files(scope, run.form)
    -- (without them every file would look new)
    if not stored then return nil, "update: could not read the stored files: " .. tostring(serr) end
    local binaries = _meta(scope, "binaries") or {}

    local files, werr, info = _walk(root, opts, stored.known, binaries)
    if not files then return nil, "update: walker failed: " .. tostring(werr) end
    if #files == 0 and #stored.paths > 0 then
        return nil, "update: no files found in " .. root .. " — the map is left as it is (memo index invalidate removes it)"
    end
    run.deadline = opts.budget_s and require("luamemo.util").now_s() + opts.budget_s or nil
    for i, fe in ipairs(files) do
        if fe.rel == opts.first then files[1], files[i] = fe, files[1]; break end
    end

    local res = { files = #files, symbols = 0, requires = 0, deleted = 0, skipped = 0, left = 0, errors = {}, scope = scope,
                  dry_run = opts.dry_run and true or false, rule_files = _rule_files(files, opts), deadline = run.deadline }
    if opts.dry_run then
        _update_files(run, files, stored, opts, res)
        return res
    end
    local ok, err = true, nil
    if stored.older then ok, err = _remove_old_imports(scope) end
    if ok and not opts.recorded then ok, err = _record_run(scope, root, opts, info.by_git, true) end
    if ok then ok, err = _came_and_gone(run, files, stored, res) end
    if not ok then return nil, "update: " .. tostring(err) end

    -- What the next update need not do again. A failure costs it time, and is said.
    local function note(what, done, why)
        if not done then res.errors[#res.errors + 1] = what .. ": " .. tostring(why) end
    end
    note("stamps", _write_stamps(scope, _update_files(run, files, stored, opts, res)))
    if not require("luamemo.util").same_value(info.binaries, binaries) then
        note("binary files", _set_meta(scope, "binaries", info.binaries))
    end
    -- (not by a read's refresh: that would be a write for every search. Its map says "brought up to date when read".)
    if not opts.budget_s then note("time of the update", _set_meta(scope, "updated", os.time())) end
    return res
end

function M.update(root, opts) return _run_with_rules(_update, root, opts) end

-- What the budget left goes on in a process of its own: `memo index refresh`, detached, as maintenance's runs are.
-- → true | false (background work is off, or it could not be started)
local function _spawn_refresh(scope)
    local maintenance, util = require("luamemo.maintenance"), require("luamemo.util")
    if not maintenance.background() or maintenance.no_process() then return false end
    return util.exec_ok(os.execute(util.detached_memo(
        { "index", "refresh", "--scope", util.shell_quote(scope), "--quiet" }, maintenance.NICE)))
end

-- When the map was last known to be right, as text | nil (no map): the last whole update, or a file indexed since.
local function _last_updated(scope)
    local t = tonumber((require("luamemo.db").value("SELECT MAX(json_extract(metadata, '$.last_indexed')) "
        .. "FROM lm_memories WHERE scope = ? AND kind = 'file'", scope)))
    return t and os.date("%Y-%m-%d %H:%M", math.max(t, tonumber(_meta(scope, "updated")) or 0))
end

local function _refresh(scope, opts)
    local rec, util = _recorded_run(scope), require("luamemo.util")
    if not rec then
        local last = _last_updated(scope)
        return last and ("last updated " .. last .. "; it can't refresh itself until `memo index update` has run once in "
            .. "the project's directory, with the options the map was made with, such as --extensions (tell the user)")
    end
    local run = { scope = scope, recorded = true, needs_git = rec.needs_git, first = opts.first }
    for _, k in ipairs(RECORDED) do run[k] = rec[k] end
    if not opts.whole then run.budget_s = require("luamemo.settings").number(cfg, "index_refresh_budget_ms") / 1000 end
    -- (one lock for all of a database's maps: a whole refresh waits for its turn, or another map's update would undo what
    -- a read said is being done)
    local wait_s = not opts.whole and require("luamemo.filelock").READ_WAIT_S or nil
    local res, err = _locked(wait_s, opts.on_wait, _update, rec.root, run)
    if not res then
        if err == M.BUSY then return err .. "; what changed lately may be missing or on other lines" end
        return "could not be refreshed: " .. tostring(err) .. "; if the project moved, `memo index update` in its directory "
            .. "sets that right"
    end
    if res.left > 0 then
        -- ("may": one written in the last seconds is among them until it has been compared)
        local where = _spawn_refresh(scope) and "being indexed in the background" or "left for the next search"
        return ("%s that may have changed %s; until then what this says of them may be old")
            :format(util.count_text(res.left, "file"), where), res
    end
    if #res.errors > 0 then
        return ("%s could not be indexed (%s)"):format(util.count_text(#res.errors, "file"), res.errors[1]), res
    end
    return nil, res
end

-- refresh(opts) → note | nil, what the update did (_update's) | nil
-- Bring a map up to date with its files, before it is read. note: one line for the reader when the map may be behind.
-- Never raises: a read answers from the map as it is.
-- With it the project's rules, which this walk finds a subfolder's new file of: result.rules, .rules_note are what
-- rules_sync.refresh answered, for who goes on to read them (rules_line, rules_sync.status_text). One budget holds for both.
-- opts: scope | project; first = "rel/path" (the file asked about: before the others); whole = true (memo index refresh:
-- no time budget, and it waits for another process's update; on_wait: ingest's)
function M.refresh(opts)
    opts = opts or {}
    if not cfg or (cfg.index_refresh == false and not opts.whole) then return nil end
    local ok, note, res = pcall(_refresh, _scope(opts), opts)
    if not ok then note, res = "could not be refreshed: " .. tostring(note), nil end
    if res then
        res.rules, res.rules_note = require("luamemo.rules_sync").refresh({ scope = res.scope, nested = res.rule_files,
            whole = opts.whole, deadline = res.deadline })
    end
    return note and ("(code map: " .. note .. ")"), res
end

-- currency(opts) → how a map stays current, in a few words for the session brief | nil (no map). Looks at no file.
function M.currency(opts)
    local scope = _scope(opts)
    local last = _last_updated(scope)
    if not last then return nil end
    if cfg.index_refresh ~= false and _recorded_run(scope) then return "brought up to date when read" end
    return "last updated " .. last
end

-- freshness(opts) → how current the map is, as one line | nil (no map), what the update did | nil. Refreshes it first.
function M.freshness(opts)
    local note, done = M.refresh(opts)
    if note then return note, done end
    local scope = _scope(opts)
    local last = _last_updated(scope)
    if not last then return nil, done end
    if cfg.index_refresh == false then return "(code map: last updated " .. last .. "; MEMO_INDEX_REFRESH is off)" end
    return "(code map: up to date with " .. _recorded_run(scope).root .. ")", done
end

M.MAX_RULES_NAMED = 20   -- rule files named under one answer

-- The files the rows of these lists are of, each once, in their order
local function _paths_of(...)
    local paths, seen = {}, {}
    for i = 1, select("#", ...) do
        for _, row in ipairs((select(i, ...))) do
            local meta = type(row.metadata) == "table" and row.metadata or {}
            local path = meta.path or meta.file_path   -- (file_path: a diff's)
            if path and not seen[path] then paths[#paths + 1], seen[path] = path, true end
        end
    end
    return paths
end

-- rules_line(opts, rows, …) → the project's rule files about the files these rows are of (luamemo.rules' covering), as the
-- line under an answer; in the rows' order | nil (none, or MEMO_RULES is off). Not named are the rules that are about no
-- file in particular: those for every task or a kind of task, of which a memory search brings the ones that fit, and those
-- a person has to name.
-- opts: scope | project; rules: their state, from the refresh made for this answer (nil: they are refreshed here)
function M.rules_line(opts, ...)
    local paths = _paths_of(...)
    if #paths == 0 then return nil end
    local scope = _scope(opts)
    local state = opts.rules or require("luamemo.rules_sync").refresh({ scope = scope })
    -- (`memo index rules --root` can follow another directory than the map: their paths are not the same)
    local rec = state and _record(scope)
    if not state or rec and rec.root ~= state.root then return nil end

    local names, seen, more = {}, {}, 0
    for _, path in ipairs(paths) do
        for _, f in ipairs(require("luamemo.rules").covering(state.files, path)) do
            if not seen[f] and f.path ~= path then
                seen[f] = true
                if #names < M.MAX_RULES_NAMED then names[#names + 1] = f.path else more = more + 1 end
            end
        end
    end
    if #names == 0 then return nil end
    return ("(rules about this code: %s%s; read them before changing it)"):format(table.concat(names, ", "),
        more > 0 and (" and %d more, which index_outline names file by file"):format(more) or "")
end

-- search(query, opts)
-- Wrapper around store.search with code-specific defaults.
-- opts: scope, project, kind, path_filter, limit, hybrid_weights
function M.search(query, opts)
    local ok, err = _ready()
    if not ok then return nil, err end

    opts = opts or {}
    local scope = _scope(opts)
    local st = _store()

    local search_args = {
        query           = query,
        scope           = scope,
        kind            = opts.kind,
        limit           = opts.limit or 20,
        hybrid_weights  = opts.hybrid_weights or { vector = 0.3, fts = 0.7 },
        skip_temporal   = true,
        skip_observations = true,
        rerank          = false,   -- MEMO_RERANK_ENABLED is for memories: on code no gain was measured, only the wait
    }
    if opts.path_filter then
        search_args.metadata_filter = { path = opts.path_filter }
    end

    return st.search(search_args)
end

-- Load all symbol rows for a given file path (direct SQL, no ranking).
-- Returns a list of { id, title, body, metadata } with metadata decoded.
local function _symbols_for_path(scope, path, limit)
    local db = require("luamemo.db")
    local rows = db.query("SELECT id, title, body, kind, metadata FROM lm_memories "
        .. "WHERE scope = ? AND kind = 'symbol' AND json_extract(metadata, '$.path') = ? "
        .. "ORDER BY CAST(json_extract(metadata, '$.line') AS INTEGER) ASC LIMIT ?",
        scope, path, math.floor(tonumber(limit) or 200))
    return rows or {}
end

-- Build a { dotted_module -> rel_path } map from the file rows in a scope.
-- This is the join key between KG facts (dotted names) and symbol rows (paths).
local function _module_path_map(scope)
    local db = require("luamemo.db")
    local rows = db.query("SELECT json_extract(metadata, '$.path') AS path FROM lm_memories "
        .. "WHERE scope = ? AND kind = 'file'", scope)
    local map = {}
    for _, r in ipairs(rows or {}) do
        if r.path then
            local mod = resolver.path_to_module(r.path)
            if mod then map[mod] = r.path end
        end
    end
    return map
end

-- explore(query, opts) → { matched, callers, callees, all }, or nil, err
--
-- Returns matched symbols PLUS one hop of dependency context:
--   callers — symbols in modules that require a matched symbol's module
--   callees — symbols in modules required by a matched symbol's module
-- All four lists hold symbol rows; `all` is the deduplicated union.
--
-- opts:
--   scope   = "codeindex:myproject"
--   limit   = N      (matched-symbol search limit; default 20)
--   depth   = 1      (one hop only; depth >= 2 not yet implemented)
--   per_mod = N      (max symbols loaded per discovered module; default 50)
function M.explore(query, opts)
    local ok, err = _ready()
    if not ok then return nil, err end

    opts = opts or {}
    local scope   = _scope(opts)
    local limit   = opts.limit or 20
    local per_mod = opts.per_mod or 50
    local st = _store()
    local kg = require("luamemo.kg")

    -- 1. Direct matches.
    local matched, serr = st.search({
        query           = query,
        scope           = scope,
        kind            = "symbol",
        limit           = limit,
        hybrid_weights  = { vector = 0.3, fts = 0.7 },
        skip_temporal   = true,
        skip_observations = true,
        rerank          = false,   -- as in M.search
    })
    if not matched then return nil, "explore: search failed: " .. tostring(serr) end

    -- Dedup tracking by row id across all legs.
    local seen = {}
    for _, row in ipairs(matched) do
        if row.id then seen[tostring(row.id)] = true end
    end

    -- 2. Collect distinct dotted module names from matched symbols (via path).
    local matched_modules = {}
    for _, row in ipairs(matched) do
        local path = row.metadata and row.metadata.path
        if path then
            local mod = resolver.path_to_module(path)
            if mod then matched_modules[mod] = true end
        end
    end

    -- 3. One-hop neighbours via KG. callers = required_by, callees = requires.
    local mod_path = _module_path_map(scope)
    local caller_mods, callee_mods = {}, {}
    for mod in pairs(matched_modules) do
        local rb = kg.query({ scope = scope, predicate = "required_by", subject = mod })
        for _, f in ipairs(rb or {}) do
            if f.object and not matched_modules[f.object] then caller_mods[f.object] = true end
        end
        local rq = kg.query({ scope = scope, predicate = "requires", subject = mod })
        for _, f in ipairs(rq or {}) do
            if f.object and not matched_modules[f.object] then callee_mods[f.object] = true end
        end
    end

    -- 4. Load symbol rows for neighbour modules; dedup against matched + each other.
    local function _collect(mod_set)
        local out = {}
        for mod in pairs(mod_set) do
            local path = mod_path[mod]
            if path then
                for _, sym in ipairs(_symbols_for_path(scope, path, per_mod)) do
                    local key = tostring(sym.id)
                    if not seen[key] then
                        seen[key] = true
                        out[#out + 1] = sym
                    end
                end
            end
        end
        return out
    end

    local callers = _collect(caller_mods)
    local callees = _collect(callee_mods)

    -- 5. Flattened, deduplicated union (matched first, then callers, then callees).
    local all = {}
    for _, r in ipairs(matched) do all[#all + 1] = r end
    for _, r in ipairs(callers) do all[#all + 1] = r end
    for _, r in ipairs(callees) do all[#all + 1] = r end

    return {
        matched = matched,
        callers = callers,
        callees = callees,
        all     = all,
    }
end

-- status(opts) → { file=N, symbol=N, dependency=N, diff=N }
-- Row counts by kind for the given scope.
function M.status(opts)
    local ok, err = _ready()
    if not ok then return nil, err end

    opts = opts or {}
    local scope = _scope(opts)
    local db = require("luamemo.db")

    local kinds = { "file", "symbol", "dependency", "diff" }
    local counts = {}
    for _, kind in ipairs(kinds) do
        -- Use a cheap FTS-free count query.
        local n, qerr = db.value("SELECT COUNT(*) FROM lm_memories WHERE scope = ? AND kind = ?", scope, kind)
        if n then
            counts[kind] = tonumber(n) or 0
        else
            counts[kind] = 0
            if qerr and opts.warn_fn then opts.warn_fn("status: " .. tostring(qerr)) end
        end
    end
    return counts
end

-- outline(path, opts) → { file = file_row|nil, symbols = {...} }, or nil, err
-- "What is defined in this file" — the read-before-editing primitive. Returns
-- the file row (path, lines, checksum) plus every symbol row for that path,
-- ordered by line. Direct SQL (no ranking, no embed).
-- opts: scope | project, per_file (symbol cap, default 200)
function M.outline(path, opts)
    local ok, err = _ready()
    if not ok then return nil, err end
    if type(path) ~= "string" or path == "" then
        return nil, "outline: path is required"
    end

    opts = opts or {}
    local scope = _scope(opts)
    local db = require("luamemo.db")

    local file_row = db.first("SELECT id, title, body, kind, metadata FROM lm_memories "
        .. "WHERE scope = ? AND kind = 'file' AND json_extract(metadata, '$.path') = ? LIMIT 1", scope, path)

    local symbols = _symbols_for_path(scope, path, opts.per_file or 200)

    return { file = file_row, symbols = symbols }
end

-- ingest_diff(diff_text_or_opts, opts)
-- Parse a unified diff string and store diff hunks as searchable memory rows.
-- diff_text_or_opts: the raw unified diff string, OR a table with .text field.
-- opts:
--   scope          = "codeindex:myproject"
--   commit_sha     = "abc1234"   (optional, stored in metadata)
--   commit_message = "..."       (optional, prepended to body)
--   author         = "..."       (optional)
-- Returns: { hunks=N, rows=N, errors={} }
function M.ingest_diff(diff_text_or_opts, opts)
    local ok, err = _ready()
    if not ok then return nil, err end

    opts = opts or {}
    local diff_text
    if type(diff_text_or_opts) == "string" then
        diff_text = diff_text_or_opts
    elseif type(diff_text_or_opts) == "table" then
        diff_text = diff_text_or_opts.text
        for k, v in pairs(diff_text_or_opts) do
            if k ~= "text" and opts[k] == nil then opts[k] = v end
        end
    end
    if not diff_text or diff_text == "" then
        return nil, "ingest_diff: diff_text is required"
    end

    local scope   = _scope(opts)
    local st      = _store()

    local hunks, perr = digester.parse(diff_text)
    if not hunks then return nil, "ingest_diff: parse failed: " .. tostring(perr) end

    local commit_sha = opts.commit_sha   or "unknown"
    local commit_msg = opts.commit_message or ""
    local author     = opts.author        or ""

    local rows = {}
    local errors = {}

    -- Batch symbol attribution: fetch every symbol row for the files this diff
    -- touches in ONE query, then match line ranges in Lua per hunk (replaces a
    -- per-hunk SELECT — N queries collapse to 1 for an N-hunk commit).
    local db = require("luamemo.db")
    local syms_by_path = {}   -- path -> { {title=, line=}, ... }
    do
        local seen, paths = {}, {}
        for _, h in ipairs(hunks) do
            if not seen[h.file_path] then
                seen[h.file_path] = true
                paths[#paths + 1] = h.file_path
            end
        end
        if #paths > 0 then
            local in_paths, paths_json = db.in_list(paths)   -- a large commit touches thousands of files
            local srows = db.query("SELECT title, json_extract(metadata, '$.path') AS path, "
                .. "CAST(json_extract(metadata, '$.line') AS INTEGER) AS line "
                .. "FROM lm_memories WHERE scope = ? AND kind = 'symbol' "
                .. "AND json_extract(metadata, '$.path') IN " .. in_paths, scope, paths_json)
            for _, r in ipairs(srows or {}) do
                if r.path then
                    local lst = syms_by_path[r.path]
                    if not lst then lst = {}; syms_by_path[r.path] = lst end
                    lst[#lst + 1] = { title = r.title, line = tonumber(r.line) }
                end
            end
        end
    end

    for _, hunk in ipairs(hunks) do
        local file_base = hunk.file_path:match("[^/\\]+$") or hunk.file_path
        local title = commit_sha:sub(1, 8) .. ": " .. hunk.file_path
                   .. " +" .. #hunk.added .. " -" .. #hunk.removed

        -- Clip body: commit message + raw hunk.
        local body_prefix = commit_msg ~= "" and (commit_msg .. "\n---\n") or ""
        local body = body_prefix .. hunk.raw_hunk
        if #body > 3000 then body = require("luamemo.util").cut_utf8(body, 3000) .. "…" end

        -- Symbol attribution: match pre-fetched symbols by line range (≤10),
        -- preserving the original BETWEEN [from_line, from_line+from_count+added].
        local sym_names = {}
        local lo = hunk.from_line
        local hi = hunk.from_line + hunk.from_count + #hunk.added
        for _, s in ipairs(syms_by_path[hunk.file_path] or {}) do
            if s.line and s.line >= lo and s.line <= hi then
                sym_names[#sym_names + 1] = s.title
                if #sym_names >= 10 then break end
            end
        end

        rows[#rows + 1] = {
            scope      = scope,
            kind       = "diff",
            title      = title,
            body       = body,
            importance = 1.2,
            tier       = 1,
            tags       = { "diff", file_base },
            metadata   = {
                commit            = commit_sha,
                author            = author,
                file_path         = hunk.file_path,
                from_line         = hunk.from_line,
                to_line           = hunk.to_line,
                added_count       = #hunk.added,
                removed_count     = #hunk.removed,
                symbols_affected  = sym_names,
            },
        }
    end

    local written = 0
    if #rows > 0 then
        local _, werr = st.write_many(rows, { dedup_strategy = "append" })
        if werr then
            errors[#errors + 1] = "write_many: " .. tostring(werr)
        else
            written = #rows
        end
    end

    return { hunks = #hunks, rows = written, errors = errors }
end

-- invalidate(path_or_scope, opts)
-- Remove index entries for a specific file or an entire project scope.
-- Also clears the matching KG dependency facts so no orphans are left behind.
-- path_or_scope: a relative file path ("luamemo/store.lua") or a scope string ("codeindex:proj", "rules:proj")
local function _invalidate(path_or_scope, opts)
    local st = _store()
    local db = require("luamemo.db")

    if path_or_scope:match("^rules:") then   -- the rules kept for a project (an ingest or `memo index rules` makes them again)
        return require("luamemo.rules_sync").forget(path_or_scope)
    elseif path_or_scope:match("^codeindex:") then
        -- Full scope wipe: memory rows + all KG facts for the scope, and what is kept about it (or a refresh makes it
        -- again) — all of it or, on an error, nothing.
        local n
        local ok, err = db.transaction(function()
            local function must(done, why) if not done then error(why, 0) end; return done end
            n = must(st.delete_where({ scope = path_or_scope }))
            must(db.run("DELETE FROM lm_kg_facts WHERE scope = ?", path_or_scope))
            for _, what in ipairs(META) do must(_forget_meta(path_or_scope, what)) end
        end)
        if not ok then return nil, err end
        return n
    else
        -- File-level wipe: memory rows for the file + that file's KG facts.
        local scope = _scope(opts)
        return _remove_file(scope, path_or_scope)
    end
end

function M.invalidate(path_or_scope, opts) return _run_locked(_invalidate, path_or_scope, opts) end

-- expose sub-modules for direct access
M.walker   = walker
M.parser   = parser
M.checksum = checksum
M.resolver = resolver
M.digester = digester
M.format   = format
M.ctags    = ctags

return M
