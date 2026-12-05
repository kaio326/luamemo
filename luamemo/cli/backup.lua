-- luamemo.cli.backup
--
-- `memo backup [PATH] [--force] [--db NAME|PATH]` — a consistent copy of this project's
-- database (or --db's), safe
-- while luamemo is in use (SQLite's VACUUM INTO copies one snapshot, other processes
-- go on reading and writing), checked before it is reported (luamemo.backup.take: a copy
-- that fails PRAGMA integrity_check is removed). PATH: a file, or a directory to put it in;
-- default <data dir>/backups/<name>-<UTC date-time>.db. --force replaces an existing PATH
-- (never the database itself). Background maintenance also takes backups on its own
-- (MEMO_BACKUP_INTERVAL_HOURS, MEMO_BACKUP_KEEP): <name>-auto-<…>.db; these by hand are
-- never removed by it. The copy is a complete luamemo database, 0600, written as
-- <PATH>.partial-<random> and renamed only once it passed its check (a file that took PATH
-- meanwhile is left as it is). To restore it: stop what uses the database, move it and its
-- -wal and -shm aside, copy the backup in under the database's name (USAGE.md, "Restore a
-- backup"); to look into it, point MEMO_DB at a copy of it.
-- The vault's secrets are in it, encrypted: reading them needs this machine's vault
-- key (by default ~/.config/luamemo/vault.key), which is not in it — nor is the
-- federation keyring (~/.config/luamemo).

local M = {}

local USAGE = "usage: memo backup [PATH] [--force] [--db NAME|PATH]\n"

local die = require("luamemo.cli._common").die_for("backup")

local exists = require("luamemo.util").exists
local is_dir = require("luamemo.util").is_dir
local realpath = require("luamemo.util").realpath   -- (symlinks and ".." resolved)

local function size_text(n)
    if n >= 1048576 then return ("%.1f MB"):format(n / 1048576) end
    if n >= 1024 then return ("%.1f KB"):format(n / 1024) end
    return n .. " bytes"
end

function M.run(argv)
    local path, force, db_name = nil, false, nil
    local i = 1
    while i <= #argv do
        local a = argv[i]
        if a == "--force" then force = true
        elseif a == "--db" and argv[i + 1] then db_name = argv[i + 1]; i = i + 1
        elseif a == "-h" or a == "--help" then io.write(USAGE); os.exit(0)
        elseif a:sub(1, 2) ~= "--" and not path then path = a
        else io.stderr:write(USAGE); die("unknown argument: " .. a, 2) end
        i = i + 1
    end

    require("luamemo.cli._common").setup_or_die(die, { db = db_name, no_embed = true })   -- a backup never embeds

    local db = require("luamemo.db")
    local src, perr = db.path()
    if not src then die(tostring(perr)) end
    if src == ":memory:" then die("an in-memory database can't be backed up") end
    if not exists(src) then die("no database at " .. src .. " yet — nothing to back up") end

    local backup = require("luamemo.backup")
    local target
    if not path then target = backup.target(src)
    elseif is_dir(path) then target = path:gsub("/+$", "") .. "/" .. backup.file_name(src)
    else target = path end
    if exists(target) then
        local rt = realpath(target)
        if rt and rt == realpath(src) then die(target .. " is the database itself") end
        if not force then die(target .. " exists — pick another path, or replace it with --force") end
        backup.remove_copy(target)
    end

    -- (the copy is read back and checked — PRAGMA integrity_check — and removed if it fails: luamemo.backup)
    local info, berr = backup.take(target)
    if not info then die(tostring(berr)) end

    io.write(("backup:    %s\n"):format(target))
    io.write(("size:      %s\n"):format(size_text(info.size)))
    io.write(("memories:  %d (checked: integrity ok)\n"):format(info.memories))
    if info.secrets > 0 then
        io.write(("secrets:   %d, encrypted — reading them needs this machine's vault key (by default "
            .. "~/.config/luamemo/vault.key), which is not in the backup\n"):format(info.secrets))
    end
    if require("luamemo.federation.policy").role() ~= "solo" then
        io.write("keyring:   the federation keyring (~/.config/luamemo) is not in it — back it up separately\n")
    end
    io.write("restore:   stop what uses the database, move it and its -wal and -shm aside, copy the backup in under the "
        .. "database's name (USAGE.md, \"Restore a backup\"); to look into it, point MEMO_DB at a copy of it\n")
end

return M
