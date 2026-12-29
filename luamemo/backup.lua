-- luamemo.backup — a checked copy of the database, by hand (`memo backup`) and on a schedule (plan Phase 16.3).
--
--   backup.target(src, kind)  → path, dir: where a backup of the database file `src` goes — <data dir>/backups (made
--                               private) / backup.file_name(src, kind): <name>-<UTC date-time>.db, or for kind "auto"
--                               <name>-auto-<id>-<UTC>.db (<id>: 8 hex digits of the database's full path, so two
--                               databases with one file name never share a rotation)
--   backup.name_of(src)       → the database's name (its file name without .db)
--   backup.id_of(src)         → 8 hex digits of SHA-256 of the database's full path
--   backup.auto_prefix(src)   → <name>-auto-<id>-: what every automatic backup's name starts with (then M.STAMP, .db)
--   backup.remove_copy(path)  removes a database file and its -wal and -shm
--   backup.take(target)       → { path, memories, secrets, size } | nil, why
--       the open database copied with SQLite's VACUUM INTO (one consistent snapshot; other processes go on reading and
--       writing) to "<target>.partial-<random>" (this run's own name), opened read-only and checked (PRAGMA
--       integrity_check, the memories counted), and only then renamed to `target` — unless a file took that name
--       meanwhile — so a copy that was cut short or fails its check never carries a backup's name (it is removed, and
--       the error says why): a backup nobody can restore from is worse than none, it is trusted.
--   backup.scheduled(cfg)     → nil (off, or not due) | { path, memories, removed, kept[, errors] } | { error }
--       at most once per MEMO_BACKUP_INTERVAL_HOURS per database (an atomic slot in lm_meta, so concurrent runs take one
--       backup), keeping the newest MEMO_BACKUP_KEEP automatic backups of this database file. When the new one holds
--       less than SHRINK of the most a backup since the floor holds (kept ones aside), the newest of those that hold
--       at least that much is recorded (lm_meta, M.KEPT) and kept besides, whatever the rotation or a count that grows
--       back says, until the person deletes the file; its time becomes the floor (only backups taken after it are
--       measured from then on, at whatever path the database is). `kept` = backup.kept() (`new` on the one recorded this run;
--       logged); a record that could not be written is in `errors`. A database emptied without an error must not push
--       every good backup out. A dead run's unfinished copy (.partial-*) is removed. A failure gives the slot back (the
--       next run tries again). memo maintain calls it before it changes anything. Only this database's "-auto-" files
--       are removed; a backup made by hand is the person's to keep.
--   backup.kept()             → { { file, path, from, to, at }, … }: the kept backups whose files are there (oldest first)
--   backup.kept_text(k)       what the session brief, memo doctor and memo maintain say about one
--   backup.SHRINK (0.5), backup.STAMP (the os.date format of a backup's time), backup.KEPT (its lm_meta key)
--
-- Why it exists: on 2026-12-02 a database was destroyed and the newest backup was 40 days old.

local db = require("luamemo.db")
local util = require("luamemo.util")
local settings = require("luamemo.settings")

local M = {}

M.SLOT = "backup:last_at"   -- (lm_meta: when the last scheduled backup was taken, µs)
M.KEPT = "backup:kept"      -- (lm_meta: the backups kept after the database shrank, and the floor: read_record)
M.SHRINK = 0.5

--- Remove a database file and its -wal and -shm.
function M.remove_copy(path)
    for _, sfx in ipairs({ "", "-wal", "-shm" }) do os.remove(path .. sfx) end
end

function M.name_of(src)
    return src:match("([^/]+)%.db$") or src:match("([^/]+)$")
end

--- 8 hex digits of SHA-256 of the database's full path (links resolved): two databases with one file name get
--- different automatic backups.
function M.id_of(src)
    local digest = require("luamemo.native.sodium").sha256(util.canonical(src) or src)
    return (digest:sub(1, 4):gsub(".", function(c) return ("%02x"):format(c:byte()) end))
end

-- A backup's time in its name (UTC, to the second), and the shape the rotation recognises it by.
M.STAMP = "!%Y%m%d-%H%M%S"
local STAMP_SHAPE = "%d%d%d%d%d%d%d%d%-%d%d%d%d%d%d"

--- Every automatic backup of `src` is named <auto_prefix><UTC>.db: <name>-auto-<id>-.
function M.auto_prefix(src)
    return M.name_of(src) .. "-auto-" .. M.id_of(src) .. "-"
end

--- The file name of a backup of `src` taken now: <name>-<UTC>.db, or for kind "auto" <name>-auto-<id>-<UTC>.db.
function M.file_name(src, kind)
    local stamp = os.date(M.STAMP)
    if kind == "auto" then return M.auto_prefix(src) .. stamp .. ".db" end
    return M.name_of(src) .. "-" .. stamp .. ".db"
end

-- Where every backup goes: <data dir>/backups.
local function backups_dir() return db.data_dir() .. "/backups" end

function M.target(src, kind)
    local dir = backups_dir()
    db.private_dir(db.data_dir())   -- (first: made here — the database may live elsewhere — it is 0700 like any data dir, not a 0755 parent)
    db.private_dir(dir)
    return dir .. "/" .. M.file_name(src, kind), dir
end

-- One value from an open database: SQLite's error, never a raise → value | nil, why.
local function value_of(b, sql)
    local ok, v, err = pcall(b.value, sql)
    if not ok then return nil, tostring(v) end
    return v, err
end

-- How many memories an open database holds — the one count a backup's check and the rotation's measure share → n | nil, why.
local function count_memories(b)
    local n, err = value_of(b, "SELECT count(*) FROM lm_memories")
    if tonumber(n) == nil then return nil, tostring(err or "no lm_memories table") end
    return tonumber(n)
end

-- What a database file holds: its integrity verdict and its memories and secrets → verdict, memories, secrets | nil, why.
local function inspect(path)
    -- (db.open takes a bare name for a database in the data directory: this is a file, wherever we are)
    local b = db.open(path:find("/", 1, true) and path or "./" .. path, { readonly = true })
    if not b then return nil, "not a database luamemo can open" end
    local verdict, verr = value_of(b, "PRAGMA integrity_check")
    local n, nerr = count_memories(b)
    local secrets = tonumber((value_of(b, "SELECT count(*) FROM lm_secrets"))) or 0
    b.close()
    if verdict ~= "ok" then return nil, tostring(verdict or verr) end
    if not n then return nil, nerr end
    return verdict, n, secrets
end

function M.take(target)
    -- (a name of this run's own: never a file someone keeps, never another backup's copy in progress)
    local partial = target .. ".partial-" .. util.random_hex(4)
    local ok, err = db.vacuum_into(partial)
    if not ok then M.remove_copy(partial); return nil, "backup: " .. tostring(err) end
    local verdict, n, secrets = inspect(partial)
    if not verdict then
        M.remove_copy(partial)
        return nil, "backup: the copy failed its check (" .. tostring(n) .. "); it was removed"
    end
    if util.exists(target) then   -- (appeared while the copy was made: never replaced)
        M.remove_copy(partial)
        return nil, "backup: " .. target .. " appeared while the copy was made; it was left as it is"
    end
    local rok, rerr = os.rename(partial, target)
    if not rok then M.remove_copy(partial); return nil, "backup: " .. tostring(rerr) end
    for _, sfx in ipairs({ "-wal", "-shm" }) do os.remove(partial .. sfx) end
    local f = io.open(target, "rb")
    local size = f and f:seek("end") or 0
    if f then f:close() end
    return { path = target, memories = n, secrets = secrets, size = size }
end

-- The files in `dir` named <prefix><UTC>.db (the automatic backups) and <prefix><UTC>.db.partial-<hex> (copies a run
-- did not finish: its process died) → backups newest first (their names sort by the time they hold), leftovers.
local function autos(dir, prefix)
    local out, leftovers = {}, {}
    local list = io.popen("ls -1 " .. util.shell_quote(dir) .. " 2>/dev/null")
    if not list then return out, leftovers end
    for f in list:lines() do
        local rest = f:sub(1, #prefix) == prefix and f:sub(#prefix + 1)
        if rest and rest:match("^" .. STAMP_SHAPE .. "%.db$") then out[#out + 1] = f
        elseif rest and rest:match("^" .. STAMP_SHAPE .. "%.db%.partial%-%x+$") then leftovers[#leftovers + 1] = f end
    end
    list:close()
    table.sort(out, function(a, b) return a > b end)
    return out, leftovers
end
M._autos = autos   -- (tests)

-- How many memories a backup holds (read-only, no integrity check: it had one when it was taken) → n | nil.
local function memories_in(path)
    local b = db.open(path, { readonly = true })
    if not b then return nil end
    local n = count_memories(b)
    b.close()
    return n
end

-- The UTC time an automatic backup's name holds (sorts as time) → "YYYYMMDD-HHMMSS" | nil.
local function stamp_of(file) return file:match("(" .. STAMP_SHAPE .. ")%.db$") end

-- The kept backups' record (lm_meta, M.KEPT): { kept = { { file, path, from, to, at }, … }, floor = <a backup's time> }.
-- `floor`: only backups taken after it are measured — the time of the newest one ever kept (the fuller backups from
-- before it no longer count, whether or not the person has deleted it). A time, not a name: the record travels with
-- the database, and at another path its backups have another name (backup.auto_prefix). `path`: where the kept file
-- is — another process may use the database under another data directory, with backups of its own elsewhere.
local function read_record()
    local ok, raw = pcall(db.value, "SELECT value FROM lm_meta WHERE key = ?", M.KEPT)
    local r = ok and type(raw) == "string" and require("luamemo.json").decode(raw) or nil
    if type(r) ~= "table" then r = {} end
    local kept = {}
    for _, k in ipairs(type(r.kept) == "table" and r.kept or {}) do
        if type(k) == "table" and type(k.file) == "string" then
            if type(k.path) ~= "string" then k.path = backups_dir() .. "/" .. k.file end   -- (an entry of older code)
            kept[#kept + 1] = k
        end
    end
    local floor = type(r.floor) == "string" and r.floor:match("^" .. STAMP_SHAPE .. "$") and r.floor or nil
    return { kept = kept, floor = floor }
end

-- The recorded kept backups whose files are still where they were kept (the others the person deleted) → those records.
local function present(record)
    local out = {}
    for _, k in ipairs(record.kept) do
        if util.exists(k.path) then out[#out + 1] = k end
    end
    return out
end

--- The backups kept because the database lost more than half its memories, whose files are still there (oldest
--- first) → { { file, path, from, to, at (µs) }, … } (empty: none). Read-only.
function M.kept()
    local out = {}
    for _, k in ipairs(present(read_record())) do
        out[#out + 1] = { file = k.file, path = k.path, from = tonumber(k.from) or 0, to = tonumber(k.to) or 0,
            at = tonumber(k.at) or 0 }
    end
    return out
end

--- What to tell the person about a kept backup (the session brief, memo doctor, memo maintain say it).
function M.kept_text(k)
    return ("%s is kept: the database went from %d to %d memories on %s (its automatic backups would have pushed "
        .. "the last full one out). Delete it once the smaller database is what you want."):format(
        k.path, k.from, k.to, (util.us_to_iso(k.at) or "?"):sub(1, 10))
end

function M.scheduled(cfg)
    local hours = settings.number(cfg, "backup_interval_hours") or 0
    if hours <= 0 then return nil end
    local src = db.path()
    if not src or src == ":memory:" or not util.exists(src) then return nil end
    local maintenance = require("luamemo.maintenance")
    if not maintenance.claim("lm_meta", "key", "value", M.SLOT, hours * 3600) then return nil end
    local target, dir = M.target(src, "auto")
    local prefix = M.auto_prefix(src)
    local earlier, leftovers = autos(dir, prefix)
    -- (this database's scheduled runs are one at a time — the slot above —, so a leftover is a dead run's)
    for _, f in ipairs(leftovers) do M.remove_copy(dir .. "/" .. f) end
    local info, err
    if util.exists(target) then
        err = "backup: " .. target .. " exists already"
    else
        info, err = M.take(target)
    end
    if not info then
        maintenance.release_claim("lm_meta", "key", "value", M.SLOT)   -- (the next run tries again)
        return { error = err }
    end
    info.removed = 0
    -- A database that lost more than half its memories (the most a backup newer than the floor holds) keeps the newest
    -- of those backups that still holds at least half: recorded (lm_meta) and kept from then on, whatever the rotation
    -- or a count that grows back says, until the person deletes it — and told every session until then. Emptied by
    -- mistake and noticed a week later, it must still be there. It becomes the floor: the fuller backups from before
    -- it never count again (deleting it does not make one of them kept), and the database emptied again after it grew
    -- back keeps the regrown database's newest backup too.
    local record = read_record()
    local held, is_held = present(record), {}
    local changed = #held < #record.kept   -- (the person deleted one: the record is written without it)
    -- (the rotation knows a kept one by its file name — the database's id and its time: however the backups directory
    -- is spelled — a trailing slash, a link, a bind mount, another case —, a match can only spare a file, never lose one)
    for _, k in ipairs(held) do is_held[k.file] = true end
    local counts, most = {}, 0
    for _, f in ipairs(earlier) do
        if not record.floor or stamp_of(f) > record.floor then   -- (kept ones are the floor or older: never measured)
            counts[f] = memories_in(dir .. "/" .. f)
            if counts[f] and counts[f] > most then most = counts[f] end
        end
    end
    local new
    if info.memories < most * M.SHRINK then
        for _, f in ipairs(earlier) do   -- (newest first; the one holding `most` qualifies, so one is always found)
            if counts[f] and counts[f] >= most * M.SHRINK then
                -- (the path from any working directory — a relative XDG_DATA_HOME, HOME unset: util.absolute)
                local path = dir .. "/" .. f
                new = { file = f, path = util.absolute(path) or path, from = most, to = info.memories, at = util.now_us() }
                break
            end
        end
        assert(new, "backup: no earlier backup holds half of the most one holds")
        held[#held + 1], is_held[new.file], record.floor, changed = new, true, stamp_of(new.file), true
    end
    if changed then
        record.kept = held
        local ok, werr = db.run("INSERT OR REPLACE INTO lm_meta (key, value) VALUES (?, ?)", M.KEPT,
            require("luamemo.json").encode(record))
        if not ok then info.errors = { "backup: the kept backups could not be recorded (" .. tostring(werr) .. ")" } end
    end
    info.kept = M.kept()
    for _, k in ipairs(info.kept) do k.new = new ~= nil and k.file == new.file or nil end
    local keep = math.max(1, settings.number(cfg, "backup_keep"))
    for i, f in ipairs((autos(dir, prefix))) do
        if i > keep and not is_held[f] then M.remove_copy(dir .. "/" .. f); info.removed = info.removed + 1 end
    end
    return info
end

return M
