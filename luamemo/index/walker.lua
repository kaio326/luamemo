-- luamemo.index.walker
-- Pure file walker. No config, no DB. Safe to require() directly.
--
-- `find` lists the files and hands them to `stat`, so one command gives every file's name, size and times and no file
-- is opened for them. A file the caller already knows (opts.known) and that has not changed since is not opened at all.

local util = require("luamemo.util")

local M = {}

local DEFAULT_EXTENSIONS   = { lua = true }
local DEFAULT_MAX_BYTES    = 512 * 1024   -- 512 KB
local BINARY_SAMPLE_BYTES  = 256
local BINARY_THRESHOLD     = 0.10         -- >10% non-printable → binary

-- Credential files are NEVER walked, whatever exclude_patterns / gitignore say:
-- index file rows keep a file's first line and symbol rows its text, and the map
-- is served to agents (index_search) — a DB URL or API key must never land there.
local SECRET_NAMES = {
    [".luamemorc"] = true, [".memorc"] = true,          -- luamemo's own config (MEMO_MASTER_KEY)
    [".env"] = true, [".envrc"] = true,
    [".pgpass"] = true, [".netrc"] = true, [".npmrc"] = true, [".pypirc"] = true,
    [".htpasswd"] = true, [".git-credentials"] = true, [".dockercfg"] = true,
    ["id_rsa"] = true, ["id_dsa"] = true, ["id_ecdsa"] = true, ["id_ed25519"] = true,
}
local SECRET_EXTS   = { pem = true, key = true, p12 = true, pfx = true, jks = true, keystore = true }
-- (.git: its config can hold a remote's address with a token in it. In a worktree or a submodule it is a file.)
local SECRET_DIRS   = { [".ssh"] = true, [".aws"] = true, [".gnupg"] = true, [".git"] = true }
-- ".env.<variant>" is a secret (.env.local, .env.production) unless it is a
-- committed template.
local ENV_TEMPLATES = { example = true, sample = true, template = true, dist = true }

local function _is_secret(rel)
    local parts = {}
    for p in rel:gmatch("[^/\\]+") do parts[#parts + 1] = p end
    local base = parts[#parts] or rel
    for i = 1, #parts do
        if SECRET_DIRS[parts[i]] then return true end
    end
    if SECRET_NAMES[base] then return true end
    local variant = base:match("^%.env%.(.+)$")
    if variant then return not ENV_TEMPLATES[variant:lower()] end
    local ext = base:match("%.([^%.]+)$")
    if ext and SECRET_EXTS[ext:lower()] then return true end
    return base:match("^lm_master_key") ~= nil      -- luamemo secrets master key
end
--- Is this (relative) path a credential file? Also secret_execute's upload check.
M.is_secret = _is_secret

-- exclude_patterns as Lua patterns, made once a walk: a relative path that holds one of them, anywhere, is excluded
-- (".git/", "vendor/"; "*": anything within one name, "**": across directories).
local function _exclude_patterns(excludes)
    local out = {}
    for i, pattern in ipairs(excludes) do
        -- Escape magic chars except * which we handle specially.
        local esc = pattern:gsub("([%%%.%+%-%?%^%$%(%)%[%]])", "%%%1")
        -- "**" is parked on a \1 sentinel while single "*" is expanded. Not \0: a
        -- Lua 5.1 pattern ends at an embedded NUL, so gsub("\0", ".*") matched the
        -- empty pattern and put ".*" between every char — each exclude became a
        -- subsequence match (".git" dropped luamemo/sensing/init.lua via g…i…t).
        out[i] = esc:gsub("%*%*", "\1"):gsub("%*", "[^/\\]*"):gsub("\1", ".*")
    end
    return out
end

local function _is_binary(path)
    local f = io.open(path, "rb")
    if not f then return false end
    local sample = f:read(BINARY_SAMPLE_BYTES) or ""
    f:close()
    if #sample == 0 then return false end
    local non_print = 0
    for i = 1, #sample do
        local b = sample:byte(i)
        if b < 9 or (b > 13 and b < 32) or b == 127 then
            non_print = non_print + 1
        end
    end
    return (non_print / #sample) > BINARY_THRESHOLD
end

-- patterns: _exclude_patterns'
local function _is_excluded(rel, patterns)
    for _, pat in ipairs(patterns) do
        if rel:find(pat) then return true end
    end
    return _is_secret(rel)
end

-- Resolve the extension-filter mode from opts.extensions.
-- Returns: all_mode (bool), exts (table). When opts.extensions == "*" the
-- walker accepts every non-binary file (the extension table is unused).
local function _resolve_exts(opts)
    local all_mode = (opts.extensions == "*")
    local exts = (type(opts.extensions) == "table") and opts.extensions or DEFAULT_EXTENSIONS
    return all_mode, exts
end

-- What `stat` is asked for each file: size, modification time, change time, name. The times to the nanosecond with GNU,
-- as decimals with BSD (macOS), in whole seconds where `stat -c` knows no decimals (busybox). Found once a process.
local _stat_cmd
local function _stat_command()
    if not _stat_cmd then
        if util.sh("stat -c %.9Y /"):match("^%d+%.%d+$") then _stat_cmd = "stat -c '%s %.9Y %.9Z %n'"
        elseif util.sh("stat -c %Y /"):match("^%d+$") then _stat_cmd = "stat -c '%s %Y %Z %n'"
        else _stat_cmd = "stat -f '%z %Fm %Fc %N'" end
    end
    return _stat_cmd
end

-- A file changed less than this many seconds before the walk gets no stamp: another write may still land in the same
-- tick of the file system's clock, with the same size, and the stamp would not show it (git's "racy" rule).
local SETTLE_S = 2

-- Directories whose files are all excluded ("node_modules/", ".git", at any depth): `find` does not go into them.
-- _is_excluded drops the same files; this only saves listing them (a node_modules holds thousands).
local function _prune_expr(root, excludes)
    local parts = {}
    for _, pat in ipairs(excludes) do
        local dir = pat:gsub("/$", "")
        if dir ~= "" and not dir:find("[%*%?%[%]\\]") and not dir:find("/$") then
            -- (-path takes a glob, and its * goes across "/": every directory whose path ends with "vendor", whose files
            -- all have "vendor/" in theirs)
            parts[#parts + 1] = "-path " .. util.shell_quote(root:gsub("[%*%?%[%]\\]", "\\%0") .. "/*" .. dir)
        end
    end
    if #parts == 0 then return "" end
    return "-type d \\( " .. table.concat(parts, " -o ") .. " \\) -prune -o"
end

-- A file extension is only safe to interpolate into a shell command (find/dir)
-- when it is purely alphanumeric. Reject anything else (quotes, spaces, shell
-- metacharacters) to prevent command injection via opts.extensions.
local function _shell_safe_ext(ext)
    return type(ext) == "string" and ext:match("^%w+$") ~= nil
end

-- What a command's output ends with, and its exit status: output without it was cut short, or never began. (No file line
-- looks like it: stat's begin with a digit, and git's names are relative.)
local DONE = "//done "

-- The lines of a command started with popen → list, its exit status | nil when DONE never came.
local function _lines(pipe)
    local out, status = {}, nil
    for line in pipe:lines() do
        local n = line:match("^" .. DONE .. "(%d+)$")
        if n then status = tonumber(n) else out[#out + 1] = line end
    end
    pipe:close()
    if not status then return nil end
    return out, status
end

-- Start listing the files under root (popen) → the pipe, read with _found.
local function _start_find(root, opts)
    local all_mode, exts = _resolve_exts(opts)

    -- In all-files mode emit no -name filter; the binary / size checks gate
    -- inclusion. Otherwise build "( -name '*.lua' -o ... )".
    local name_expr = ""
    if not all_mode then
        local name_parts = {}
        for ext in pairs(exts) do
            if _shell_safe_ext(ext) then
                name_parts[#name_parts + 1] = ("-name '*.%s'"):format(ext)
            elseif opts.warn_fn then
                opts.warn_fn("skipping unsafe extension: " .. tostring(ext))
            end
        end
        name_expr = #name_parts > 0
            and ("\\( " .. table.concat(name_parts, " -o ") .. " \\)")
            or  ""
    end

    -- -H: a root that is a link is followed; a link in the tree is not. A name holding a newline is left out: its second
    -- half would read as a line of its own, and could name any file (through a link in the tree, one outside it).
    local q = util.shell_quote(root)
    return io.popen(("if [ -d %s ]; then find -H %s %s -type f ! -path '*\n*' %s -exec %s {} + 2>/dev/null; echo \"%s$?\"; fi")
        :format(q, q, _prune_expr(root, opts.exclude_patterns or {}), name_expr, _stat_command(), DONE))
end

-- What _start_find's command listed, without the excluded files → list of { path, rel, size, stamp }, find's exit status
-- (0, or 1: something could not be read, or was gone before `stat` came to it) | nil, err
-- started: when the walk began (seconds).
local function _found(pipe, root, opts, started)
    local lines, status
    if pipe then lines, status = _lines(pipe) end
    if not lines then return nil, "walker: cannot list " .. root .. " (no such directory?)" end
    if status > 1 then return nil, ("walker: listing %s was cut short (find: exit status %d)"):format(root, status) end
    local excludes, under = _exclude_patterns(opts.exclude_patterns or {}), root .. "/"
    local results = {}
    for _, line in ipairs(lines) do
        local size, mtime, ctime, path = line:match("^(%d+) (%S+) (%S+) (.+)$")
        if path and path:sub(1, #under) == under then
            local rel = path:sub(#under + 1)
            if not _is_excluded(rel, excludes) then
                local settled = started - (tonumber(ctime) or started) >= SETTLE_S
                results[#results + 1] = { path = path, rel = rel, size = tonumber(size),
                                          stamp = settled and (size .. " " .. mtime .. " " .. ctime) or nil }
            end
        end
    end
    return results, status
end

-- Does the listing lack a file the caller knows?
local function _lacks_known(files, known)
    local there = {}
    for _, f in ipairs(files) do there[f.rel] = true end
    for rel in pairs(known) do if not there[rel] then return true end end
    return false
end

local function _norm(root)
    return (root:gsub("[/\\]+$", ""))
end

-- Is root in a git work tree, as far as the file system says (a `.git` in it or above it, one we may not read too)?
local function _has_git(root)
    local dir = util.canonical(root)
    while dir do
        -- (no util.exists_path: that is a process per directory, at every read of a map without git)
        -- "/.": the name is looked up, and only a directory opened: opening a FIFO would wait for ever.
        local f, _, code = io.open(dir .. "/.git/.", "r")
        if f then f:close() end
        if f or code ~= 2 then return true end   -- 2: ENOENT
        dir = dir ~= "/" and dir:match("^(.*)/[^/]*$") or nil
    end
    return false
end

-- The files git treats as part of the project under root: tracked + untracked
-- files that are not gitignored (global excludes included), as rel paths.
-- _start_git starts the command (popen), _git_visible reads it → the set, or nil
-- — the caller then keeps the plain walk — when root is not inside a git work
-- tree, or root itself is gitignored (the caller explicitly chose ignored
-- content, e.g. a scratch dir; filtering would empty it) | nil, err when root is
-- in a work tree and git cannot list it (no git, another owner's repository, a
-- damaged index): the plain walk would take in what git ignores.
local ROOT_IGNORED = 200   -- (not an exit status of git's)
local function _start_git(root)
    local git = "git -C " .. util.shell_quote(root)
    return io.popen(("if %s check-ignore -q . 2>/dev/null; then echo \"%s%d\"; else %s -c core.quotepath=off ls-files "
        .. "--cached --others --exclude-standard 2>/dev/null; echo \"%s$?\"; fi"):format(git, DONE, ROOT_IGNORED, git, DONE))
end

local function _git_visible(pipe, root)
    local lines, status
    if pipe then lines, status = _lines(pipe) end
    if status == ROOT_IGNORED then return nil end
    if status ~= 0 then
        if not _has_git(root) then return nil end
        return nil, "walker: git cannot list " .. root .. ", so the files it ignores can't be left out (`git status` there "
            .. "says why; `memo index … --no-gitignore` takes them all in)"
    end
    local set = {}
    for _, rel in ipairs(lines) do set[rel] = true end
    return set
end

-- Drop walked files git ignores. ls-files lists a submodule as one gitlink
-- entry (its directory), so a file whose ancestor directory is in the set lives
-- in a submodule and is kept.
local function _filter_gitignored(files, visible)
    local kept = {}
    for _, f in ipairs(files) do
        local keep = visible[f.rel]
        if not keep then
            local dir = f.rel:match("^(.*)/[^/]*$")
            while dir and not keep do
                keep = visible[dir]
                dir = dir:match("^(.*)/[^/]*$")
            end
        end
        if keep then kept[#kept + 1] = f end
    end
    return kept
end

-- Public API
-- walk(root, opts) → list of { path, rel, size, stamp, unchanged }, nil, info | nil, err (root is no directory, the
-- listing did not run to its end — a short list would make the caller drop the files missing from it — or git, in a
-- git work tree, can't say what it ignores)
--   stamp     = the file's size and times as one string: the same stamp, the same content. nil when the file changed
--               too recently to tell (SETTLE_S): compare its content.
--   unchanged = true when opts.known holds this very stamp for the file
--   info      = { by_git = was git's list used, binaries = { [rel] = stamp } the files left out as binary }
-- opts:
--   known            = { [rel] = stamp | false } (from an earlier walk: such a file is not opened; false: known, its
--                       content to be compared)
--   binaries         = { [rel] = stamp }        (an earlier walk's info.binaries: left out again without being opened)
--   extensions       = { lua=true, ... } | "*"  (default: { lua=true };
--                       "*" = every non-binary text file, no extension filter,
--                       including extensionless files like Makefile/Dockerfile)
--   max_file_bytes   = number                   (default: 524288)
--   exclude_patterns = { "pattern", ... }       (matched against rel path and basename)
--   respect_gitignore = bool                    (default true: inside a git work tree,
--                       skip files git ignores; tracked files are always kept)
--   needs_git         = bool                    (an error when root is no longer in a git work tree: without git's
--                       list the files it ignored would come in)
--   warn_fn          = function(msg)            (called for skipped files)
-- Credential files (.env, .luamemorc, *.pem, id_rsa, .ssh/, …) are always skipped.
function M.walk(root, opts)
    opts = opts or {}
    root = _norm(root)

    -- Both commands are started before either is read: they run at the same time.
    local known = opts.known or {}
    local started = util.now_s()
    local asks_git = opts.respect_gitignore ~= false
    local git  = asks_git and _start_git(root) or nil
    local find = _start_find(root, opts)
    local files, status = _found(find, root, opts, started)
    local visible, git_err
    if asks_git then visible, git_err = _git_visible(git, root) end
    if files and status == 1 and _lacks_known(files, known) then
        -- Deleted, or on a part of the list that was lost (a `stat` that was killed)? A second listing tells.
        files, status = _found(_start_find(root, opts), root, opts, started)
    end
    if not files then return nil, status end
    if git_err then return nil, git_err end
    if opts.needs_git and not visible then return nil, "walker: git cannot list " .. root .. " any more" end
    if visible then files = _filter_gitignored(files, visible) end

    -- Only what is left, and not known from before, is opened.
    local max_bytes, kept = opts.max_file_bytes or DEFAULT_MAX_BYTES, {}
    local was_binary, binaries = opts.binaries or {}, {}
    for _, f in ipairs(files) do
        f.unchanged = f.stamp ~= nil and known[f.rel] == f.stamp
        if f.size > max_bytes then
            if opts.warn_fn then opts.warn_fn("skipping (too large): " .. f.rel) end
        elseif f.unchanged then
            kept[#kept + 1] = f
        elseif (f.stamp and was_binary[f.rel] == f.stamp) or _is_binary(f.path) then
            binaries[f.rel] = f.stamp
        else
            kept[#kept + 1] = f
        end
    end
    return kept, nil, { by_git = visible ~= nil, binaries = binaries }
end

return M
