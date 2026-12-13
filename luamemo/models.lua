-- luamemo/models.lua — the models luamemo names, and their installation (plan Phase 5.4; D7, owner 2026-12-02).
--
-- A listed model is pinned: its source repository and revision, its licence, and each file's size and SHA-256.
-- `memo model install NAME` downloads the files from a copy in luamemo's own GitHub releases (luamemo connects
-- only where it already does: the project's releases), checks each against the SHA-256 listed here — which comes
-- with the rock, not with the download — and installs the folder by renaming it into place: a new folder, never
-- files rewritten under a process that has the old ones mapped (a file truncated while mapped raises SIGBUS).
-- Any other model is used by path. Gemma-licensed files are never mirrored (D7). The copies luamemo made of a listed
-- model (potion-base-8M-f16: half precision; potion-base-8M-q8: 8 bits; both with a compact vocabulary) are pinned
-- the same way; anyone can make them again, byte for byte, with eval/release/static_copy.lua.
--
--   models.LIST, models.get(name) → entry | nil
--   models.pick_static(ram_mb) → name   the static model for a machine (calibrate; memo model install with no name)
--   models.dir(entry)        → <data dir>/models/<name>-<revision, 7 hex>
--   models.check(entry, dir, {verify}) → true | nil, why  (DIR holds the listed files: sizes; verify: SHA-256s)
--   models.installed(entry, {verify}) → dir | nil, why   (sizes always; verify: every SHA-256 too)
--   models.asset_name(entry, file), models.asset_url(entry, file)  (<name>-<revision, 7 hex>-<file> in the release)
--   models.resolve(spec)     → dir, entry | nil, why    a listed name (installed) or a folder's path
--   models.install(name, {say}) → dir | nil, why         nothing is left behind on a failure
--   models.names(), models.size(entry) (bytes, all files)

local util = require("luamemo.util")

local M = {}

M.REPO_URL = "https://github.com/kaio326/luamemo"
-- The GitHub release that holds the copies, apart from luamemo's version tags: a model does not change with
-- luamemo, so its URL stays the same across releases. Its assets are named <name>-<revision, 7 hex>-<file>.
M.RELEASE = "models-1"

-- The static model memo calibrate (and memo model install with no name, by memory alone) picks for a machine (owner,
-- 2026-12-12: the static embedder has no default; calibrate defines it): the 8-bit copy when the machine reports less
-- memory available than this, the half-precision copy otherwise — and when it can't tell (macOS has no MemAvailable).
-- The full-precision potion-base-8M stays listed, and is never picked: the half-precision copy gives the same vectors
-- to 3·10⁻⁸.
M.LOW_RAM_MB = 1024

--- The listed static model for a machine with `ram_mb` MiB available (nil: unknown) → name.
function M.pick_static(ram_mb)
    if type(ram_mb) == "number" and ram_mb < M.LOW_RAM_MB then return "potion-base-8M-q8" end
    return "potion-base-8M-f16"
end

local MIT_PERMISSION = [[
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of
the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
]]

local RELEASE_PAGE = M.REPO_URL .. "/releases/tag/" .. M.RELEASE

-- potion-base-8M, as Minish Lab publishes it. Its licence paragraph is every copy's too.
local POTION_LICENCE = [[
Licence: MIT, as the model card states (it gives no copyright line; the Model2Vec library's licence reads
"Copyright (c) 2024 Thomas van Dongen"). The MIT licence's permission notice:

]] .. MIT_PERMISSION
local POTION_CONFIG = { name = "config.json", size = 202,
    sha256 = "2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553" }
local POTION = {
    name = "potion-base-8M", kind = "static", dim = 256,
    source = "https://huggingface.co/minishlab/potion-base-8M",
    revision = "bf8b056651a2c21b8d2565580b8569da283cab23",
    licence = "MIT",
    about = "Model2Vec static embeddings (English), distilled from BAAI/bge-base-en-v1.5 by Minish Lab",
    files = {
        { name = "model.safetensors", size = 30236760,
          sha256 = "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2" },
        { name = "tokenizer.json", size = 683666,
          sha256 = "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50" },
        POTION_CONFIG,
    },
}
POTION.notice = ([[
potion-base-8M — Model2Vec static embeddings by Minish Lab (Stephan Tulkens, Thomas van Dongen),
distilled from BAAI/bge-base-en-v1.5.
Source: %s, revision %s,
copied unchanged into luamemo's GitHub releases (%s).
]]):format(POTION.source, POTION.revision, RELEASE_PAGE) .. POTION_LICENCE

-- tokenizer.json in the compact form both copies share (static_copy.lua writes it the same for either).
local POTION_WORDPIECE = { name = "tokenizer.wordpiece", size = 219769,
    sha256 = "766008afc5911f4706dc28860563c58093e29abda351cf34945db2f41bd0e5ab" }

-- One of luamemo's own copies of potion-base-8M (plan 6.9), made by `eval/release/static_copy.lua potion-base-8M
-- FORMAT`, byte for byte the same each time: potion-base-8M's source, revision, licence, kind and dimension, its config.json
-- unchanged, the compact vocabulary, and the table c.table (the copy's model.safetensors). c.title: the notice's
-- first line ("<name> — c.title"); c.change: what the table became, the notice's "Modified by" text.
local function potion_copy(c)
    return {
        name = c.name, kind = POTION.kind, dim = POTION.dim,
        source = POTION.source, revision = POTION.revision, licence = POTION.licence,
        about = c.about,
        notice = ([[
%s — luamemo's %s copy of potion-base-8M, Model2Vec static embeddings by Minish Lab
(Stephan Tulkens, Thomas van Dongen), distilled from BAAI/bge-base-en-v1.5.
Source: %s, revision %s.
Modified by luamemo (eval/release/static_copy.lua): %s
]]):format(c.name, c.title, POTION.source, POTION.revision, c.change:format(RELEASE_PAGE)) .. POTION_LICENCE,
        files = { c.table, POTION_WORDPIECE, POTION_CONFIG },
    }
end

M.LIST = {
    -- (the table rounded to half precision; vectors within 3·10⁻⁸ of the full-precision model's in cosine, the same
    -- search results on the golden set)
    potion_copy({
        name = "potion-base-8M-f16", title = "half-precision",
        about = "potion-base-8M in half precision, made by luamemo: half the download and about half the memory, the "
            .. "same vectors to 3·10⁻⁸",
        change = [[
the "embeddings" table rounded from 32-bit to 16-bit floats,
and tokenizer.json rewritten as tokenizer.wordpiece (the same vocabulary, one token per line); config.json
unchanged. Published in luamemo's GitHub releases (%s).]],
        table = { name = "model.safetensors", size = 15118424,
            sha256 = "3955b8a3acf2d48c6a88e980c002eb842336cafee896ee39e15007e05ee16229" },
    }),
    -- (each row as 8-bit integers times one 32-bit scale: the scale is the row's largest magnitude / 127 as a float,
    -- each value / scale rounded half away from zero; vectors within 8·10⁻⁵ of the full-precision model's in cosine,
    -- the same golden-set scores)
    potion_copy({
        name = "potion-base-8M-q8", title = "8-bit",
        about = "potion-base-8M in 8 bits, made by luamemo for machines with little memory: a quarter of the download "
            .. "and a third of the memory, the same vectors to 8·10⁻⁵",
        change = [[
each row of the "embeddings" table stored as 8-bit integers
and one 32-bit scale (a new "scales" table), and tokenizer.json rewritten as tokenizer.wordpiece (the same
vocabulary, one token per line); config.json unchanged. Published in luamemo's GitHub releases
(%s).]],
        table = { name = "model.safetensors", size = 7677440,
            sha256 = "980a34b9ae3590d3d5702fb952be9a115091788f7b66311668bf071c10fade6e" },
    }),
    POTION,
}

--- A listed model by name → entry | nil.
function M.get(name)
    for _, e in ipairs(M.LIST) do
        if e.name == name then return e end
    end
end

--- The listed names, in order, as one text ("a, b").
function M.names()
    local out = {}
    for _, e in ipairs(M.LIST) do out[#out + 1] = e.name end
    return table.concat(out, ", ")
end

--- All of a listed model's files, in bytes.
function M.size(e)
    local n = 0
    for _, f in ipairs(e.files) do n = n + f.size end
    return n
end

--- Where luamemo installs models: <data dir>/models.
function M.root() return util.data_dir() .. "/models" end

--- A listed model's folder: <data dir>/models/<name>-<revision, 7 hex> (another revision installs beside it).
function M.dir(e) return ("%s/%s-%s"):format(M.root(), e.name, e.revision:sub(1, 7)) end

--- A listed model's file as an asset of the models release: <name>-<revision, 7 hex>-<file>.
function M.asset_name(e, f) return ("%s-%s-%s"):format(e.name, e.revision:sub(1, 7), f.name) end

--- The URL of a listed model's file in luamemo's releases.
function M.asset_url(e, f)
    return ("%s/releases/download/%s/%s"):format(M.REPO_URL, M.RELEASE, M.asset_name(e, f))
end

--- Is a listed model installed? → its folder | nil, why. Every file's size is checked; with opts.verify every
--- file's SHA-256 too (memo model status and install pay that: every file read, 30 MB for potion-base-8M).
function M.installed(e, opts)
    local refusal = util.data_dir_refusal()
    if refusal then return nil, "no place for models: " .. refusal end
    local dir = M.dir(e)
    if not util.is_dir(dir) then return nil, "not installed — memo model install " .. e.name end
    local ok, why = M.check(e, dir, opts)
    if not ok then return nil, why .. " — reinstall: memo model install " .. e.name end
    return dir
end

--- Does DIR hold the listed entry's files: each one's size, and its SHA-256 with opts.verify? → true | nil, the
--- first file that doesn't (installed copies, and the release's assets before they are staged).
function M.check(e, dir, opts)
    for _, f in ipairs(e.files) do
        local path = dir .. "/" .. f.name
        local size = util.file_size(path)
        if size ~= f.size then
            return nil, ("%s is %s, not the listed %d bytes"):format(path, size and (size .. " bytes") or "missing", f.size)
        end
        if opts and opts.verify and require("luamemo.fetch").sha256_file(path) ~= f.sha256 then
            return nil, ("%s differs from the listed file (SHA-256)"):format(path)
        end
    end
    return true
end

--- What a model setting names → the folder, and the listed entry when it is one | nil, why. A listed name must
--- be installed; anything with a "/" is a folder's path, used as it is (the user's own model).
function M.resolve(spec)
    if type(spec) ~= "string" or spec == "" then return nil, "no model named" end
    local e = M.get(spec)
    if e then
        local dir, why = M.installed(e)
        if not dir then return nil, spec .. ": " .. why end
        return dir, e
    end
    if spec:find("/", 1, true) then
        if not util.is_dir(spec) then return nil, spec .. " is not a folder" end
        return spec, nil
    end
    return nil, ("%s is neither a model luamemo lists (%s) nor a folder's path"):format(spec, M.names())
end

-- rm -rf, only of a folder directly under the models root.
local function remove_tree(path) return util.remove_under(M.root(), path) end
M._remove_tree = remove_tree   -- (tests)

--- Download a listed model, check every file, put the folder in place. → its folder | nil, why. An installed
--- copy whose sizes and checksums are right is kept; a damaged one is replaced (a new folder, renamed in).
function M.install(name, opts)
    opts = opts or {}
    local say = opts.say or function(_) end
    local e = M.get(name)
    if not e then return nil, ("%s is not a model luamemo lists (%s)"):format(tostring(name), M.names()) end
    local refusal = util.data_dir_refusal()
    if refusal then return nil, "no place to install it: " .. refusal .. " — fix that first" end
    local dir = M.dir(e)
    if M.installed(e, { verify = true }) then return dir end
    util.private_dir(util.data_dir())
    util.private_dir(M.root())
    local stage = ("%s/.%s.part-%s"):format(M.root(), e.name, util.random_hex(4))
    util.private_dir(stage)
    local fetch = require("luamemo.fetch")
    for _, f in ipairs(e.files) do
        local url = M.asset_url(e, f)
        say(("downloading %s (%s)"):format(url, util.size_text(f.size)))
        local ok, why = fetch.get(url, stage .. "/" .. f.name, f.sha256)
        if not ok then
            remove_tree(stage)
            return nil, ("%s: %s — not installed"):format(f.name, why)
        end
    end
    local nf = io.open(stage .. "/NOTICE", "wb")
    if nf then nf:write(e.notice); nf:close() end
    -- (a damaged copy goes aside first: rename never lands on a folder that has files)
    local old
    if util.is_dir(dir) then
        old = ("%s/.%s.old-%s"):format(M.root(), e.name, util.random_hex(4))
        if not os.rename(dir, old) then remove_tree(stage); return nil, "couldn't move the old copy aside: " .. dir end
    end
    local ok, err = os.rename(stage, dir)
    if not ok then
        if old then os.rename(old, dir) end
        remove_tree(stage)
        return nil, "couldn't put it in place: " .. tostring(err)
    end
    if old then remove_tree(old) end
    return dir
end

return M
