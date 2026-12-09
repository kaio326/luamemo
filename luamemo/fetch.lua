-- luamemo/fetch.lua — downloading a file that a checksum shipped with luamemo vouches for: the prebuilt GGUF
-- runtime (embedders/native/bundle.lua), the eval kit and its datasets (cli/eval.lua), the models luamemo names
-- (models.lua). One way to download and one way to check, so every download is held to the same rules:
--   * HTTPS only, redirects too, TLS 1.2 or newer (file:// only when a test points a release URL at a directory);
--   * nothing a download wrote is kept unless its SHA-256 is the one expected: it lands in `<dest>.part-<random>`
--     and is renamed over `dest` only after the check (a new file, never one rewritten in place — a model another
--     process has mapped keeps its old file).
--
--   fetch.sha256_file(path)            → hex digest | ""  (sha256sum / shasum, which stream; else libsodium)
--   fetch.download(url, dest)          → true | false     (no check: the caller checks)
--   fetch.get(url, dest, sha256)       → true | nil, why, kind  (download, check, rename; nothing left on a failure)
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
    local data = f:read("*a"); f:close()
    local ok, digest = pcall(require("luamemo.native.sodium").sha256, data or "")
    return ok and util.to_hex(digest):lower() or ""
end

--- Download `url` to `dest` with curl. → true | false. HTTPS only, redirects too.
function M.download(url, dest)
    local file = url:match("^file://") ~= nil
    local proto = file and "--proto =file" or "--proto =https --proto-redir =https --tlsv1.2"
    return util.exec_ok(os.execute(("curl -fsSL %s --retry 2 -o %s %s"):format(proto, shq(dest), shq(url))))
end

--- Download `url`, check it against `sha256` (64 hex digits), and put it at `dest`. → true | nil, why, kind — kind
--- is "checksum" (the download isn't the file expected), "download" (it didn't arrive), or "setup" (no checksum to
--- check against, no curl, a hash that couldn't be computed, a rename that failed); nothing is left behind on a
--- failure. Callers word the reason by `kind`, never by matching `why`'s text.
function M.get(url, dest, sha256)
    if type(sha256) ~= "string" or #sha256 ~= 64 or not sha256:match("^%x+$") then
        return nil, "no checksum to check " .. url .. " against", "setup"
    end
    if sh("command -v curl") == "" then return nil, "curl is needed to download " .. url, "setup" end
    local want = sha256:lower()
    local part = dest .. ".part-" .. util.random_hex(4)
    if not M.download(url, part) then os.remove(part); return nil, "download failed: " .. url, "download" end
    local got = M.sha256_file(part)
    if got == "" then
        os.remove(part)
        return nil, "couldn't compute the SHA-256 of the download (sha256sum, shasum or libsodium)", "setup"
    end
    if got ~= want then
        os.remove(part)
        return nil, ("doesn't match the checksum (got %s, want %s)"):format(got, want), "checksum"
    end
    local ok, err = os.rename(part, dest)
    if not ok then os.remove(part); return nil, "couldn't put it in place: " .. tostring(err), "setup" end
    return true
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
