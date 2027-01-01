-- luamemo.rules_sync
-- The rules of a repository (luamemo.rules) as memories, in step with their files: each section of a rule file is a memory
-- of tier 3, kind "rule", in the scope rules:<project>. Only the files change them: this module alone uses the policy's
-- "rules" capability for that (luamemo.federation.policy), so no tool, no command, no feedback and no maintenance does.
-- (store.reembed_scope has it too: it gives the same texts the vectors of another embedder.)
--
--   scope_for(opts)      → opts.scope when it is a rules: scope, else rules:<the project of opts.scope, opts.project or
--                          MEMO_SCOPE> (luamemo.index.scope_for's rule)
--   start(root, opts)    → state | nil, why
--                          A person's step (memo calibrate, memo index ingest / update / rules): from now on the scope
--                          follows the rule files of this directory. Refused while it follows another one that is still
--                          there. The one-time copies an earlier memo calibrate made of these files go (drop_copies);
--                          opts.memory_scope: where they are, nil: repo:<project>.
--                          opts.nested: the rule files of subfolders, when the caller has walked the project
--                          (index.rule_files' answer); without it they are looked for. opts.dry_run: only read.
--   refresh(opts)        → state | nil (no rules are kept for this scope), note
--                          Before the rules are read: brings the memories in step with the files. When nothing changed
--                          that is a few small reads. Never raises, and waits at most MEMO_INDEX_REFRESH_BUDGET_MS for
--                          new texts to be embedded; the rest goes on at the next call. note: one line, when the
--                          memories may be behind the files. opts.nested: as start's; without it the ones found last.
--                          opts.whole: wait for all of it (memo index refresh). opts.deadline: when to stop embedding
--                          (util.now_s), where the caller has used some of that budget already.
--   forget(scope)        → how many memories went | nil, why   (the scope follows no directory any more)
--   summary(state)       → what is kept, on one line
--   problems(state, max) → a line for each problem, at most `max` (nil: MAX_SHOWN); how many more there are
--   lines(state, max)    → the summary, how many copies went, and the problems, a line each
--   status_text(opts, done) → the lines and the note of a refresh, as one text | nil: no rules are kept. done:
--                          index.refresh's result, when it has just made that refresh
--
-- A state: { scope, root, files = luamemo.rules' (start: each with its sections), problems = its, sections = how many
-- memories are kept of them, dry_run = nothing was written, behind = the memories may not say yet what the files say,
-- copies = how many old ones went }.

local db      = require("luamemo.db")
local json    = require("luamemo.json")
local policy  = require("luamemo.federation.policy")
local rules   = require("luamemo.rules")
local util    = require("luamemo.util")

local M = {}

M.OFF = "MEMO_RULES is off"   -- start's `why` when it did nothing, and that is no failure
M.MAX_SECTIONS = 2000         -- memories made of one project's rules: each has to be embedded
-- What a file's memories look like. Raise it when the same file would give other ones: they are then made again.
local FORM = 8

local cfg
function M.configure(config) cfg = config end
local function off() return not cfg or cfg.rules_enabled == false end

function M.scope_for(opts)
    opts = opts or {}
    if policy.is_rules(opts.scope) then return opts.scope end
    local index = require("luamemo.index")
    return "rules:" .. index.project_of(index.scope_for(opts))
end

-- ---------------------------------------------------------------------------
-- What is kept about a scope, in lm_meta under its name: { root, nested = the rule files of subfolders, files = { [path] =
-- the sum of its text }, form, sections, cut (counted's) }. Written when the memories say what the files say, so it is
-- what they are compared with; and while nothing changed no file has to be split into its sections again.
-- ---------------------------------------------------------------------------

local function decoded(text)
    local rec = type(text) == "string" and json.decode(text)
    return type(rec) == "table" and type(rec.root) == "string" and type(rec.files) == "table" and rec or nil
end

-- What this process saw last of a scope: the record's text, the record, and the files read (the next reading's `known`, so
-- that luamemo.rules need not go over the ones that did not change). By database: a process can open another one.
local seen = {}
local function memory_of(scope)
    local key = tostring(db.path()) .. "\0" .. scope
    seen[key] = seen[key] or {}
    return seen[key]
end

local function record(scope)
    local mine, text = memory_of(scope), db.meta(scope)
    if text ~= mine.text or not mine.rec then mine.text, mine.rec = text, decoded(text) end
    return mine.rec
end

local function sum_of(file)
    file.sum = file.sum or (#file.text .. ":" .. util.djb2_hex(file.text))
    return file.sum
end

local function in_step(rec, files)
    if rec.form ~= FORM then return false end
    local had = 0
    for _ in pairs(rec.files) do had = had + 1 end
    if had ~= #files then return false end
    for _, f in ipairs(files) do if rec.files[f.path] ~= sum_of(f) then return false end end
    return true
end

-- ---------------------------------------------------------------------------
-- From files to memories
-- ---------------------------------------------------------------------------

local function sections_of(file)
    file.sections = file.sections or require("luamemo.markdown").sections(file.text, file.path)
    return file.sections
end

-- How many memories the files make, and the first file that is not kept whole | nil (MAX_SECTIONS)
local function counted(files)
    local n, cut = 0, nil
    for _, f in ipairs(files) do
        n = n + #sections_of(f)
        if n > M.MAX_SECTIONS then cut = cut or f.path end
    end
    return math.min(n, M.MAX_SECTIONS), cut
end

-- The files' memories, as store.write_many takes them: the first MAX_SECTIONS
local function rows_of(scope, files)
    local cap, rows = policy.capability("rules"), {}
    for _, f in ipairs(files) do
        for _, s in ipairs(sections_of(f)) do
            if #rows == M.MAX_SECTIONS then return rows end
            rows[#rows + 1] = {
                scope = scope, kind = "rule", title = s.title, body = s.body, tags = { "rule", f.tool },
                metadata = { path = f.path, section = s.key, when = f.when },
                importance = 1, decay_rate = 0, tier = 3, _cap = cap,
            }
        end
    end
    return rows
end

-- sections, cut: counted's
local function state_of(scope, root, files, problems, sections, cut)
    if cut then
        problems[#problems + 1] = { path = cut, why = ("not all of it is kept, and nothing of the files after it: %d "
            .. "sections are the most"):format(M.MAX_SECTIONS) }
    end
    return { scope = scope, root = root, files = files, problems = problems, sections = sections }
end

-- rules.read; a directory with nothing in it is an error: one that is not mounted looks so, and its rules are not gone.
local function read(root, nested, known)
    local files, problems = rules.read(root, { nested = nested, known = known })
    if files and #files == 0 and #(require("luamemo.native.fs").names(root) or {}) == 0 then
        return nil, "nothing is in " .. root
    end
    return files, problems
end

-- Make the memories say what the files say, and note it. → true | nil, why (store.OUT_OF_TIME: go on with the next call)
local function write(scope, root, nested, files, deadline)
    local done, err = require("luamemo.store").sync_where(
        { scope = scope, kind = "rule", _cap = policy.capability("rules") }, rows_of(scope, files), deadline)
    if not done then return nil, err end
    local sums = {}
    for _, f in ipairs(files) do sums[f.path] = sum_of(f) end
    local sections, cut = counted(files)
    local ok, werr = db.set_meta(scope,
        json.encode({ root = root, nested = nested, files = sums, form = FORM, sections = sections, cut = cut }))
    if not ok then return nil, werr end
    return true
end

-- One process at a time: two would both write the memories of a changed file.
local function locked(wait_s, on_wait, fn, ...)
    return require("luamemo.filelock").run(db.sibling(".rules.lock"), wait_s, on_wait, fn, ...)
end

local function _forget(scope)
    local n, err = require("luamemo.store").delete_where({ scope = scope, kind = "rule", _cap = policy.capability("rules") })
    if not n then return nil, err end
    local ok, derr = db.forget_meta(scope)
    if not ok then return nil, derr end
    return n
end

function M.forget(scope)
    if not policy.is_rules(scope) then return nil, "not a rules: scope: " .. tostring(scope) end
    local had, n, err = locked(nil, nil, _forget, scope)
    if not had then return nil, n end
    return n, err
end

-- ---------------------------------------------------------------------------
-- A person's step
-- ---------------------------------------------------------------------------

-- The files memo calibrate wrote into the memory before Phase 18 that are read as rules now. (It wrote two more,
-- .aider.conf.yml and .copilot/instructions.md, and a .cursor/rules that was a file: nothing stands for their copies.)
local COPIED = { "CLAUDE.md", "AGENTS.md", ".cursorrules", ".github/copilot-instructions.md" }

-- Their copies: made once, as ordinary memories that never followed the files. (A memory that was merged into one of them
-- has its own title since, and stays.) → how many went
local function drop_copies(memory_scope)
    local rows = db.query("SELECT id FROM lm_memories WHERE scope = ? AND kind = 'fact' AND title GLOB 'Agent instructions*' "
        .. "AND json_extract(metadata, '$.calibrate') = 1 AND json_extract(metadata, '$.source') IN ("
        .. db.placeholders(#COPIED) .. ") AND EXISTS (SELECT 1 FROM "
        .. "json_each(COALESCE(NULLIF(lm_memories.tags, ''), '[]')) WHERE value = 'agent-instructions')",
        memory_scope, unpack(COPIED)) or {}
    local n = 0
    for _, r in ipairs(rows) do if require("luamemo.store").delete(r.id) then n = n + 1 end end
    return n
end

local function _start(scope, root, opts)
    local rec = record(scope)
    local project = scope:sub(#"rules:" + 1)
    local there = rec and util.canonical(rec.root .. "/")   -- (nil: gone, or moved)
    if there and there ~= root then
        return nil, ("%s holds the rules of %s, not of %s. For rules of its own, give this project another name: memo index "
            .. "rules --project NAME"):format(scope, there, root)
    end
    local nested, missed = opts.nested, nil
    if not nested then
        nested, missed = require("luamemo.index").rule_files(root, { scope = "codeindex:" .. project })
    end
    nested = nested or rec and rec.nested or {}
    local mine = memory_of(scope)
    local files, problems = read(root, nested, mine.files)
    if not files then return nil, problems end
    if missed then
        problems[#problems + 1] = { path = ".", why = "the rule files of subfolders could not be looked for: " .. missed }
    end
    if not opts.dry_run then
        if #files == 0 and not rec then return state_of(scope, root, files, problems, 0) end   -- (nothing to follow yet)
        local ok, err = write(scope, root, nested, files)
        if not ok then return nil, err end
        mine.files = files
    end
    local state = state_of(scope, root, files, problems, counted(files))
    state.dry_run = opts.dry_run and true or nil
    if not opts.dry_run then state.copies = drop_copies(opts.memory_scope or "repo:" .. project) end
    return state
end

function M.start(root, opts)
    opts = opts or {}
    local scope = M.scope_for(opts)
    if off() then
        if cfg and record(scope) and not opts.dry_run then M.forget(scope) end
        return nil, M.OFF
    end
    local real = util.canonical(root .. "/")
    if not real then return nil, "no such directory: " .. tostring(root) end
    if opts.dry_run then return _start(scope, real, opts) end
    local had, state, err = locked(nil, opts.on_wait, _start, scope, real, opts)
    if not had then return nil, state end
    return state, err
end

-- ---------------------------------------------------------------------------
-- Before a read
-- ---------------------------------------------------------------------------

local BUSY = "another process is bringing them up to date"

-- Under the lock: another process may have been here since the record was read. It is right then, or the next read is.
local function write_unless_changed(scope, text, ...)
    if db.meta(scope) ~= text then return nil, BUSY end
    return write(scope, ...)
end

local function _refresh(opts)
    local scope = M.scope_for(opts)
    local rec = record(scope)
    if not rec then return nil end
    local wait_s = not opts.whole and require("luamemo.filelock").READ_WAIT_S or nil
    if off() then locked(wait_s, nil, _forget, scope); return nil end
    local mine = memory_of(scope)
    local nested = opts.nested or rec.nested or {}
    local files, problems = read(rec.root, nested, mine.files)
    if not files then
        return nil, "could not be read again: " .. problems .. "; if the project moved, `memo index rules` in it sets that right"
    end
    mine.files = files
    local note
    if not in_step(rec, files) then
        local deadline = opts.deadline
        if not deadline and not opts.whole then
            deadline = util.now_s() + require("luamemo.settings").number(cfg, "index_refresh_budget_ms") / 1000
        end
        local had, ok, err = locked(wait_s, nil, write_unless_changed, scope, mine.text, rec.root, nested, files, deadline)
        if not had then ok, err = nil, ok or BUSY end
        if not ok then
            note = err == BUSY and BUSY
                or err == require("luamemo.store").OUT_OF_TIME
                    and "a rule file changed, and not all of it is searchable yet; the next search goes on with it"
                or "could not be brought up to date: " .. tostring(err)
        end
        rec = record(scope) or rec
    end
    local state = state_of(scope, rec.root, files, problems, rec.sections, rec.cut)
    state.behind = note and true or nil
    return state, note
end

function M.refresh(opts)
    if not cfg then return nil end
    local ok, state, note = pcall(_refresh, opts or {})
    if not ok then state, note = nil, "could not be brought up to date: " .. tostring(state) end
    return state, note and ("(the repository's rules: " .. note .. ")")
end

-- ---------------------------------------------------------------------------
-- In words
-- ---------------------------------------------------------------------------

M.MAX_SHOWN = 10

function M.summary(state)
    local how = state.dry_run and "would be kept, of" or state.behind and "following" or "in step with"
    return ("rules: %s, %s (%s), %s %s"):format(util.count_text(#state.files, "file"), util.count_text(state.sections, "section"),
        state.scope, how, state.root)
end

function M.problems(state, max)
    local out = {}
    for i = 1, math.min(#state.problems, max or M.MAX_SHOWN) do
        out[i] = ("%s: %s"):format(state.problems[i].path, state.problems[i].why)
    end
    return out, #state.problems - #out
end

function M.lines(state, max)
    local out = { M.summary(state) }
    if (state.copies or 0) > 0 then
        out[2] = ("  %s of these files, made once by an earlier memo calibrate, went"):format(
            state.copies == 1 and "1 copy" or state.copies .. " copies")
    end
    local problems, more = M.problems(state, max)
    for _, p in ipairs(problems) do out[#out + 1] = "  " .. p end
    if more > 0 then out[#out + 1] = ("  … and %d more"):format(more) end
    return out
end

function M.status_text(opts, done)
    local state, note
    if done then state, note = done.rules, done.rules_note else state, note = M.refresh(opts) end
    local out = state and M.lines(state) or {}
    out[#out + 1] = note
    return #out > 0 and table.concat(out, "\n") or nil
end

return M
