-- luamemo/fetch.lua — downloading a file that a checksum shipped with luamemo vouches for: the prebuilt GGUF
-- runtime (embedders/native/bundle.lua), the eval kit and its datasets (cli/eval.lua), the models luamemo names
-- (models.lua). One way to download and one way to check, so every download is held to the same rules:
--   * HTTPS only, redirects too, TLS 1.2 or newer (file:// only when a test points a release URL at a directory);
--   * nothing a download wrote is kept unless its SHA-256 is the one expected: it lands in `<dest>.part-<random>`
--     and is renamed over `dest` only after the check (a new file, never one rewritten in place — a model another
--     process has mapped keeps its old file).
--
--   * a download that breaks off, or stands still for a minute, is gone on with for as long as more arrives; a large
--     file (a model) by a later call too: get's opts.part names the file it grows in, which is kept until it is whole.
--     The check is the whole file's.
--
--   fetch.sha256_file(path)            → hex digest | ""  (sha256sum / shasum; else libsodium: a piece at a time)
--   fetch.download(url, part, opts)    → true | nil, why  (into `part`, from where it ends; no check: the caller checks)
--   fetch.get(url, dest, sha256, opts) → true | nil, why, kind  (download, check, rename; nothing left on a failure)
--       opts.part       the file to grow in, kept on a failure for the next call to go on with; removed when it is not
--                       the file expected, or the server can't go on from where it ends (then: from the start)
--       opts.size       how large the whole file is: no more than that is taken, and a part that is whole is not asked
--                       for again
--       opts.progress   curl's progress bar, on stderr
--   fetch.get_release(url, dest, sha256) → the same, for a file of luamemo's own release (a mismatch said as such)

local util = require("luamemo.util")
local shq, sh = util.shell_quote, util.sh

local M = {}

--- The file's SHA-256, hex (lower case): sha256sum / shasum (they stream), else in process (libsodium). "" when the
--- file can't be read.
function M.sha256_file(path)
    for _, cmd in ipairs({ "sha256sum", "shasum -a 256" }) do
        if sh("command -v " .. cmd:match("^%S+")) ~= "" then
            local hex = sh(cmd .. " " .. shq(path)):match("^(%x+)")
            if hex and #hex == 64 then return hex:lower() end
        end
    end
    local f = io.open(path, "rb")
    if not f then return "" end
    local ok, digest = pcall(require("luamemo.native.sodium").sha256_pieces, function() return f:read(1048576) end)
    f:close()
    return ok and util.to_hex(digest):lower() or ""
end

-- What curl may speak: HTTPS only, redirects too.
local function protocols(url)
    return url:match("^file://") and "--proto =file" or "--proto =https --proto-redir =https --tlsv1.2"
end

M.TRIES = 3   -- how often a download may break off without a byte more, before it is given up
M.PAUSE = 2   -- seconds before the next try, and as many more each time

local TOO_LARGE = "it is larger than the file expected"
-- curl's exit codes that another try does not change
local FINAL = { [1] = "not a protocol it may use", [23] = "it can't be written (is the disk full?)",
                [37] = "it can't be read", [63] = TOO_LARGE }

-- What a run of curl came to, by its exit code and the HTTP status (0: none) → "done", or what to do now and why:
-- "stop"; "restart", from the start; "again", from where the part ends
local function outcome(exit, http)
    if exit == 0 then return "done" end
    if FINAL[exit] then return "stop", FINAL[exit] end
    local why = exit == 22 and "HTTP " .. http or "curl: exit " .. tostring(exit)
    if exit == 33 or exit == 36 or http == 416 then return "restart", why end   -- (it can't go on from there)
    if http == 408 or http == 429 then return "again", why end                  -- (too slow, too many)
    if http >= 400 and http < 500 then return "stop", why end                   -- (the server's answer)
    return "again", why
end

--- Download `url` into `part`, from where `part` ends (opts: size, progress, see above). → true | nil, why. True says
--- only that the server has no more to give: the caller checks what arrived. HTTPS only, redirects too.
function M.download(url, part, opts)
    local size = opts and opts.size
    -- The shell's limit on a file, beside curl's: before curl 8.4 --max-filesize does nothing when the server gives no
    -- length, and the disk would fill up. (In blocks of 512 bytes, in some shells 1,024: up to twice as much. 64 MB more
    -- than the file, because it holds for whatever curl writes to, a log its messages are sent to as well)
    local limit = size and ("ulimit -f %d 2>/dev/null; "):format(math.floor((size + 67108864) / 512)) or ""
    -- (popen, not os.execute: Ctrl-C must end this process too, not only the curl it waits for. A transfer that
    -- stands still for a minute is broken off)
    local cmd = ("%scurl -fL %s %s --connect-timeout 30 --speed-limit 1000 --speed-time 60 %s -C - -w '%%{http_code}' "
        .. "-o %s %s; echo \" $?\""):format(limit, protocols(url), opts and opts.progress and "--progress-bar" or "-sS",
        size and ("--max-filesize %d"):format(size) or "", shq(part), shq(url))
    local now = util.file_size(part) or 0
    if size and now > size then os.remove(part); now = 0 end
    local idle, most = 0, now   -- (most: the largest the part has been, so that a server that only ever starts over is
    while now ~= size do        -- given up too)
        local p = io.popen(cmd)
        local http, exit = (p and p:read("*a") or ""):match("(%d*) (%d+)%s*$")
        if p then p:close() end
        local what, why = outcome(tonumber(exit), tonumber(http) or 0)
        now = util.file_size(part) or 0
        if size and now > size then what, why = "stop", TOO_LARGE; os.remove(part) end
        if what == "done" then return true end
        if what == "stop" then return nil, why end
        if what == "restart" then os.remove(part); now = 0 end
        idle = now > most and 0 or idle + 1
        most = math.max(most, now)
        if idle >= M.TRIES then return nil, why end
        util.sh("sleep " .. M.PAUSE * (idle + 1))
    end
    return true
end

-- get, with the checksum in lower case, and the part's name → true | nil, why, kind; the part is left as it is
local function get_by(url, part, dest, want, opts)
    local ok, why = M.download(url, part, opts)
    if not ok then return nil, ("download failed: %s (%s)"):format(url, why), "download" end
    local got = M.sha256_file(part)
    if got == "" then
        return nil, "couldn't compute the SHA-256 of the download (sha256sum, shasum or libsodium)", "setup"
    end
    if got ~= want then
        return nil, ("doesn't match the checksum (got %s, want %s)"):format(got, want), "checksum"
    end
    ok, why = os.rename(part, dest)
    if not ok then return nil, "couldn't put it in place: " .. tostring(why), "setup" end
    return true
end

--- Download `url`, check it against `sha256` (64 hex digits), and put it at `dest`. → true | nil, why, kind — kind
--- is "checksum" (the download isn't the file expected), "download" (it didn't arrive), or "setup" (no checksum to
--- check against, no curl, a hash that couldn't be computed, a rename that failed); nothing is left behind on a
--- failure, but for opts.part (above). Callers word the reason by `kind`, never by matching `why`'s text.
function M.get(url, dest, sha256, opts)
    if type(sha256) ~= "string" or #sha256 ~= 64 or not sha256:match("^%x+$") then
        return nil, "no checksum to check " .. url .. " against", "setup"
    end
    if sh("command -v curl") == "" then return nil, "curl is needed to download " .. url, "setup" end
    local kept = opts and opts.part
    local part = kept or dest .. ".part-" .. util.random_hex(4)
    -- (pcall: Ctrl-C arrives as an error)
    local ran, ok, why, kind = pcall(get_by, url, part, dest, sha256:lower(), opts)
    if not (ran and ok) and (not kept or kind == "checksum") then os.remove(part) end
    if not ran then error(ok, 0) end
    return ok, why, kind
end

--- fetch.get for one of a luamemo release's own files (the prebuilt runtime, the eval kit), whose checksum ships
--- with this release: a download that doesn't match is said as such. → true | nil, why, kind
function M.get_release(url, dest, sha256)
    local ok, why, kind = M.get(url, dest, sha256)
    if ok then return true end
    if kind == "checksum" then why = ("the download %s — the checksum this release ships; not installed"):format(why) end
    return nil, why, kind
end

return M
