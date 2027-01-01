-- luamemo.cli.index
-- `memo index` subcommands: ingest, update, refresh, search, outline, explore, status, rules, invalidate, diff
-- Called via: cmd_local_lua index <subcommand> [flags]

local M = {}

-- ---------------------------------------------------------------------------
-- Setup helper: load luamemo and configure it from the MEMO_* env vars.
-- Config construction is shared with the other CLI entrypoints via _common.
-- ---------------------------------------------------------------------------
local common = require("luamemo.cli._common")
local location = require("luamemo.index.format").location
local util = require("luamemo.util")

-- Everything this command prints goes through these two: a file's name, a line of code, an error that names them are
-- what some repository holds, and none of it may reach the terminal as an escape sequence.
local function printer(stream)
    return function(...)
        for i = 1, select("#", ...) do stream:write(util.printable_text((select(i, ...)))) end
    end
end
local say, warn = printer(io.stdout), printer(io.stderr)

-- no_embed: without the embedder's probe (its model loads when something needs it)
local function setup(no_embed)
    return common.setup_or_die(common.die_for("index"), { prefix = "setup failed: ", no_embed = no_embed })
end

-- ---------------------------------------------------------------------------
-- Argument parser
-- ---------------------------------------------------------------------------
local function parse_args(argv)
    local flags = {}
    local positional = {}
    local i = 1
    while i <= #argv do
        local a = argv[i]
        if a:sub(1, 2) == "--" then
            local key = a:sub(3):gsub("%-", "_")
            local val = argv[i + 1]
            if val and val:sub(1, 2) ~= "--" then
                flags[key] = val
                i = i + 2
            else
                flags[key] = true
                i = i + 1
            end
        else
            positional[#positional + 1] = a
            i = i + 1
        end
    end
    return flags, positional
end

-- Apply the scan-related flags shared by ingest and update onto an opts table:
--   --exclude a,b,c       comma-separated exclude patterns, ADDED to the defaults
--                         (.git/, vendor/, node_modules/)
--   --no-gitignore        also index files git ignores (default: skip them)
--   --extensions lua,py   narrow the walk (or "*" for all text files; default)
--   --no-symbols          file-level index only (skip symbol extraction)
--   --embed-file-rows     also embed file rows (default: file rows are FTS-only)
--   --no-ctags            disable universal-ctags enrichment for non-native langs
-- Credential files (.env, .luamemorc, *.pem, …) are never indexed, whatever the flags.
local function apply_scan_opts(opts, flags)
    if flags.exclude and flags.exclude ~= true then
        local excludes = {}
        for _, p in ipairs(require("luamemo.index").DEFAULT_EXCLUDES) do excludes[#excludes + 1] = p end
        for p in flags.exclude:gmatch("[^,]+") do excludes[#excludes + 1] = p end
        opts.exclude_patterns = excludes
    end
    if flags.no_gitignore then opts.respect_gitignore = false end
    if flags.extensions and flags.extensions ~= true then
        if flags.extensions == "*" then
            opts.extensions = "*"
        else
            local exts = {}
            for raw in flags.extensions:gmatch("[^,]+") do
                local e = raw:gsub("%s+", ""):gsub("^%.", "")
                if e ~= "" then exts[e] = true end
            end
            opts.extensions = exts
        end
    end
    if flags.no_symbols then opts.symbols = false end
    if flags.embed_file_rows then opts.file_row_embeddings = true end
    if flags.no_ctags then opts.use_ctags = false end
    return opts
end

-- Said once when another process is changing a code map (the lock of luamemo.index).
local function on_wait() warn("memo index: another process is updating the code map — waiting for it\n") end

-- Bring the map up to date before it is read, as the MCP tools do; what may be behind is said on stderr. → the state of
-- the project's rules, for print_rules | nil
local function refresh(index, opts)
    local note, done = index.refresh(opts)
    if note then warn(note .. "\n") end
    return done and done.rules
end

-- The rule files about the code just listed (index.rules_line)
local function print_rules(index, scope, rules, ...)
    local line = index.rules_line({ scope = scope, rules = rules }, ...)
    if line then say(line, "\n") end
end

-- What an ingest or an update did, and what went wrong.
local function report(result)
    say(("\n[done] files=%d symbols=%d dependencies=%d errors=%d scope=%s\n"):format(
        result.files, result.symbols, result.requires, #result.errors, result.scope))
    if #result.errors > 0 then
        say("Errors:\n")
        for _, e in ipairs(result.errors) do say("  " .. e .. "\n") end
    end
    -- (a project that keeps no rules is told nothing about them)
    if result.rules and #result.rules.files + #result.rules.problems > 0 then
        say(table.concat(require("luamemo.rules_sync").lines(result.rules), "\n"), "\n")
    end
end

-- ---------------------------------------------------------------------------
-- Subcommands: ingest, update (name: which, a function of luamemo.index)
-- They index EVERY text file by default (whole-repo). Narrow with
-- `--extensions lua,py` or store file rows only with `--no-symbols` to limit
-- embedding volume / cost on large repos.
-- ---------------------------------------------------------------------------
local function cmd_scan(name, argv)
    local flags, _ = parse_args(argv)
    local luamemo = setup()
    local root    = flags.root or "."
    local dry_run = flags.dry_run and true or false

    say(("[memo index %s] root=%s scope=%s dry_run=%s\n"):format(
        name, root, flags.scope or "(auto)", tostring(dry_run)))
    io.flush()

    local result, err = luamemo.index[name](root, apply_scan_opts({
        scope   = flags.scope,
        project = flags.project,
        dry_run = dry_run,
        replace = flags.replace and true or nil,   -- (update's)
        on_wait = on_wait,
        progress_fn = function(rel, syms, done, total)
            say(("[%d/%d] %s → %d symbols\n"):format(done, total, rel, syms))
            io.flush()
        end,
    }, flags))
    if not result then
        warn(("memo index %s: %s\n"):format(name, tostring(err)))
        os.exit(1)
    end

    report(result)
end

-- ---------------------------------------------------------------------------
-- Subcommand: refresh
-- An update from the directory and with the options the map was made with, from anywhere and with no time budget. What a
-- read of the map starts in the background when more changed than it waits for (--quiet: prints nothing, exits 0; a
-- failure is in the maintenance log). While another process is updating a map of this database it waits for its turn.
-- ---------------------------------------------------------------------------
local function cmd_refresh(argv)
    local flags, _ = parse_args(argv)
    -- In the background it computes with as few threads as memo maintain; a model takes its threads when it is loaded.
    local luamemo = setup(flags.quiet)
    if flags.quiet then luamemo.config.gguf_threads = luamemo.config.maintain_threads end
    local opts = { scope = flags.scope, project = flags.project, whole = true, on_wait = not flags.quiet and on_wait or nil }
    local note, result = luamemo.index.refresh(opts)
    if flags.quiet then
        if note then
            require("luamemo.fold").log({ run = "index refresh", scope = luamemo.index.scope_for(opts), error = note })
        end
        return
    end
    if result then report(result) end
    if note then warn(note .. "\n"); os.exit(1) end
    if not result then
        warn("memo index refresh: no code map for " .. luamemo.index.scope_for(opts) .. " (memo index ingest)\n")
        os.exit(1)
    end
end

-- ---------------------------------------------------------------------------
-- Subcommand: search
-- ---------------------------------------------------------------------------
local function cmd_search(argv)
    local flags, positional = parse_args(argv)
    local query = positional[1]
    if not query or query == "" then
        warn("usage: memo index search <query> [--scope S] [--kind K] [--limit N]\n")
        os.exit(2)
    end
    local luamemo = setup()

    local opts = {
        scope  = flags.scope,
        kind   = flags.kind,
        limit  = tonumber(flags.limit) or 20,
    }

    local rules = refresh(luamemo.index, { scope = flags.scope })
    local rows, err = luamemo.index.search(query, opts)
    if not rows then
        warn("memo index search: " .. tostring(err) .. "\n")
        os.exit(1)
    end

    if #rows == 0 then
        say("(no results)\n")
        return
    end

    for i, r in ipairs(rows) do
        say(("[%d] %s  [%s]  %s\n  %s\n"):format(
            i, r.title or "", r.kind or "", location(r) or "",
            util.cut_utf8(r.body or "", 120)))
    end
    print_rules(luamemo.index, flags.scope, rules, rows)
end

-- ---------------------------------------------------------------------------
-- Subcommand: status
-- ---------------------------------------------------------------------------
local function cmd_status(argv)
    local flags, _ = parse_args(argv)
    local luamemo = setup()
    local opts = { scope = flags.scope, project = flags.project }

    local fresh, done = luamemo.index.freshness(opts)
    local counts, err = luamemo.index.status(opts)
    if not counts then
        warn("memo index status: " .. tostring(err) .. "\n")
        os.exit(1)
    end

    local scope_str = luamemo.index.scope_for(opts)
    say(("scope: %s\n"):format(scope_str))
    for kind, n in pairs(counts) do
        say(("  %-12s %d\n"):format(kind, n))
    end
    if fresh then say(fresh .. "\n") end
    local rules = require("luamemo.rules_sync").status_text(opts, done)
    if rules then say(rules, "\n") end
end

-- ---------------------------------------------------------------------------
-- Subcommand: rules
-- Load the project's rule files (as an ingest does), and list them; with a path, only those about that file.
-- --memory-scope (memo calibrate's): where an earlier one wrote its copies of these files, which go (default: repo:<project>).
-- ---------------------------------------------------------------------------
local WHEN = { always = "every task", described = "when it fits", manual = "only when named",
    none = "no file: its patterns can't be read, or can't be used" }

local function cmd_rules(argv)
    local flags, positional = parse_args(argv)
    local rules_sync = require("luamemo.rules_sync")
    setup()
    local root = type(flags.root) == "string" and flags.root or util.env("MEMO__PROJECT_DIR") or "."
    local state, err = rules_sync.start(root, { scope = flags.scope, project = flags.project, on_wait = on_wait,
        dry_run = flags.dry_run and true or nil, memory_scope = flags.memory_scope })
    if not state then
        if err == rules_sync.OFF then say("(MEMO_RULES is off: no rules are kept)\n"); return end
        warn("memo index rules: " .. tostring(err) .. "\n")
        os.exit(1)
    end
    local path = positional[1]
    local list = state.files
    if path then
        path = path:gsub("^%./", "")
        path = util.below(state.root, path) or path
        list = require("luamemo.rules").covering(state.files, path)
        if #list == 0 then say("(no rule file is about " .. path .. " in particular)\n"); return end
    end
    for _, f in ipairs(list) do
        local when, about = WHEN[f.when], require("luamemo.rules").about(f)
        say(("%-44s %-11s %s\n"):format(f.path, util.count_text(#f.sections, "section"),
            when and about and when .. ": " .. about or when or about))
    end
    if path then return end
    if #list == 0 then say("(no rule files in " .. state.root .. ")\n") end
    -- (every problem: this is where the other commands, which show the first few, send for the rest)
    say(flags.dry_run and "(--dry-run: nothing was written)\n" or "",
        table.concat(rules_sync.lines(state, #state.problems), "\n"), "\n")
end

-- ---------------------------------------------------------------------------
-- Subcommand: outline
-- ---------------------------------------------------------------------------
local function cmd_outline(argv)
    local flags, positional = parse_args(argv)
    local path = positional[1]
    if not path or path == "" then
        warn("usage: memo index outline <path> [--scope S]\n")
        os.exit(2)
    end
    local index = setup().index
    local rules = refresh(index, { scope = flags.scope, first = path })
    local res, err = index.outline(path, { scope = flags.scope })
    if not res then
        warn("memo index outline: " .. tostring(err) .. "\n")
        os.exit(1)
    end
    say(index.format.outline(res.file, res.symbols), "\n")
    print_rules(index, flags.scope, rules, { res.file }, res.symbols)
end

-- ---------------------------------------------------------------------------
-- Subcommand: invalidate
-- ---------------------------------------------------------------------------
local function cmd_invalidate(argv)
    local flags, positional = parse_args(argv)
    local target = positional[1] or flags.scope
    if not target then
        warn("usage: memo index invalidate <file|scope> [--scope S]\n")
        os.exit(2)
    end
    local luamemo = setup()
    local opts = { scope = flags.scope, project = flags.project, on_wait = on_wait }

    local n, err = luamemo.index.invalidate(target, opts)
    if not n and err then
        warn("memo index invalidate: " .. tostring(err) .. "\n")
        os.exit(1)
    end
    say(("deleted %d rows for: %s\n"):format(n or 0, target))
end

-- ---------------------------------------------------------------------------
-- Subcommand: diff
-- ---------------------------------------------------------------------------
local function cmd_diff(argv)
    local flags, _ = parse_args(argv)
    local luamemo = setup()

    local diff_text
    local source_label

    if flags.commit then
        -- git diff <commit>~1..<commit>
        local sha = flags.commit
        -- Security: this value is interpolated into a shell command, so it must
        -- be a plain git ref. Reject anything outside a conservative ref charset
        -- to prevent command injection (e.g. --commit 'x; rm -rf ~').
        if type(sha) ~= "string" or #sha > 100 or not sha:match("^[%w][%w._/%-]*$") then
            warn("memo index diff: invalid --commit ref (allowed: letters, digits, . _ / -)\n")
            os.exit(2)
        end
        local pipe = io.popen(('git diff %s~1 %s 2>/dev/null'):format(sha, sha))
        if not pipe then
            warn("memo index diff: cannot run git diff\n")
            os.exit(1)
        end
        diff_text = pipe:read("*a")
        pipe:close()
        source_label = "commit " .. sha

    elseif flags.file then
        local f, ferr = io.open(flags.file, "r")
        if not f then
            warn("memo index diff: " .. tostring(ferr) .. "\n")
            os.exit(1)
        end
        diff_text = f:read("*a")
        f:close()
        source_label = flags.file

    elseif flags.stdin then
        diff_text = io.read("*a")
        source_label = "stdin"

    else
        warn("usage: memo index diff --commit SHA | --file FILE | --stdin\n")
        os.exit(2)
    end

    if not diff_text or diff_text == "" then
        say("(empty diff — nothing to ingest)\n")
        return
    end

    local opts = {
        scope          = flags.scope,
        project        = flags.project,
        commit_sha     = flags.commit or "unknown",
        commit_message = flags.message or "",
        author         = flags.author or "",
    }

    say(("[memo index diff] source=%s scope=%s\n"):format(source_label, opts.scope or "(auto)"))
    io.flush()

    local result, err = luamemo.index.ingest_diff(diff_text, opts)
    if not result then
        warn("memo index diff: " .. tostring(err) .. "\n")
        os.exit(1)
    end

    say(("[done] hunks=%d rows=%d errors=%d\n"):format(
        result.hunks, result.rows, #result.errors))
    if #result.errors > 0 then
        for _, e in ipairs(result.errors) do say("  " .. e .. "\n") end
    end
end

-- ---------------------------------------------------------------------------
-- Subcommand: explore
-- ---------------------------------------------------------------------------
local function cmd_explore(argv)
    local flags, positional = parse_args(argv)
    local query = positional[1]
    if not query or query == "" then
        warn("usage: memo index explore <query> [--scope S] [--limit N]\n")
        os.exit(2)
    end
    local luamemo = setup()

    local opts = {
        scope = flags.scope,
        limit = tonumber(flags.limit) or 20,
    }

    local rules = refresh(luamemo.index, { scope = flags.scope })
    local res, err = luamemo.index.explore(query, opts)
    if not res then
        warn("memo index explore: " .. tostring(err) .. "\n")
        os.exit(1)
    end

    local function _print_group(label, rows)
        say(("\n%s (%d):\n"):format(label, #rows))
        for _, r in ipairs(rows) do
            say(("  %-40s %s\n"):format(r.title or "", location(r) or ""))
        end
    end

    _print_group("matched", res.matched)
    _print_group("callers (required_by)", res.callers)
    _print_group("callees (requires)", res.callees)
    say(("\ntotal unique symbols: %d\n"):format(#res.all))
    print_rules(luamemo.index, flags.scope, rules, res.all)
end

-- ---------------------------------------------------------------------------
-- Entry point
-- ---------------------------------------------------------------------------
local USAGE = "usage: memo index <ingest|update|refresh|search|outline|explore|status|rules|invalidate|diff> [opts]\n"

function M.run(argv)
    argv = argv or {}
    local subcmd = table.remove(argv, 1)
    if not subcmd then
        warn(USAGE)
        os.exit(2)
    end

    if     subcmd == "ingest" or subcmd == "update" then cmd_scan(subcmd, argv)
    elseif subcmd == "refresh"    then cmd_refresh(argv)
    elseif subcmd == "outline"    then cmd_outline(argv)
    elseif subcmd == "search"     then cmd_search(argv)
    elseif subcmd == "status"     then cmd_status(argv)
    elseif subcmd == "rules"      then cmd_rules(argv)
    elseif subcmd == "invalidate" then cmd_invalidate(argv)
    elseif subcmd == "diff"       then cmd_diff(argv)
    elseif subcmd == "explore"    then cmd_explore(argv)
    else
        warn("memo index: unknown subcommand: " .. subcmd .. "\n")
        warn(USAGE)
        os.exit(2)
    end
end

return M
