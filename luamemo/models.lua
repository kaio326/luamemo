-- luamemo/models.lua — the models luamemo names, and their installation (plan Phase 5.4; D7, owner 2026-12-02).
--
-- A listed model is pinned: its source repository and revision, its licence, and each file's size and SHA-256.
-- `memo model install NAME` downloads the files from a copy in luamemo's own GitHub releases (luamemo connects
-- only where it already does: the project's releases), checks each against the SHA-256 listed here — which comes
-- with the rock, not with the download — and installs the folder by renaming it into place: a new folder, never
-- files rewritten under a process that has the old ones mapped (a file truncated while mapped raises SIGBUS).
-- An install that is cut short keeps what has arrived, and the next one goes on with it (a language model is 1.9 GB).
-- Any other model is used by path. Files under the Gemma Terms of Use are never mirrored (D7); Gemma 4 is under the
-- Apache License 2.0. The copies luamemo made of a listed model are pinned the same way, and anyone can make them
-- again, byte for byte: potion-base-8M-f16 (half precision) and -q8 (8 bits), both with a compact vocabulary, with
-- eval/release/static_copy.lua; gemma-4-E2B (the form luamemo's own engine reads) with eval/nn/gemma4_convert.lua.
--
--   models.LIST, models.get(name) → entry | nil      entry.kind: "static" (a static embedder's: entry.dim) or
--                            "language" (a language model for luamemo's own engine, luamemo.nn.gemma4)
--   models.pick_static(ram_mb) → name   the static model for a machine (calibrate; memo model install with no name)
--   models.dir(entry)        → <data dir>/models/<name>-<revision, 7 hex>
--   models.check(entry, dir, {verify}) → true | nil, why  (DIR holds the listed files: sizes; verify: SHA-256s)
--   models.installed(entry, {verify}) → dir | nil, why   (sizes always; verify: every SHA-256 too)
--   models.unfinished(entry) → bytes, folder | nil        what an install cut short has left
--   models.asset_name(entry, file), models.asset_url(entry, file)  (<name>-<revision, 7 hex>-<file> in the release)
--   models.resolve(spec, kind) → dir, entry | nil, why   a listed name of that kind (installed) or a folder's path
--   models.install(name, {say, progress}) → dir | nil, why   (progress: a bar on stderr as each file arrives)
--   models.names([kind]), models.size(entry) (bytes, all files)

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

-- Gemma 4 E2B for luamemo's own engine (plan 8.7): made by eval/nn/gemma4_convert.lua from Google's "mobile" files, the
-- same bytes each time. Google's repository holds no NOTICE file; the licence's text goes with the model, as it asks.
local GEMMA = {
    name = "gemma-4-E2B", kind = "language",
    source = "https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers",
    revision = "dd693ff40353f057ca5f07e945ad867f4afbf2ec",
    licence = "Apache-2.0",
    about = "Gemma 4 E2B (instruct) by Google DeepMind, its language part in the form luamemo's own engine reads: "
        .. "weights of 2, 4 and 8 bits, about 1 GB of memory in use",
    files = {
        -- (https://www.apache.org/licenses/LICENSE-2.0.txt)
        { name = "LICENSE", size = 11358, sha256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30" },
        { name = "model.safetensors", size = 2018086087,
          sha256 = "697c9b88605b6c76d4996b8179bf44580715293fd430e1e24b143fabdae56fd0" },
    },
}
GEMMA.notice = ([[
gemma-4-E2B — luamemo's copy of Gemma 4 E2B (instruct), "mobile" version, a language model by Google DeepMind.
Source: %s, revision %s.
Licence: Apache License, Version 2.0, as the model card states; its text is in the file LICENSE.
Modified by luamemo (eval/nn/gemma4_convert.lua): the language part only (the parts that see and hear are left out),
in one file in luamemo's own form: the weights' codes as Google published them, in another order, and their scales
multiplied out; the tokenizer beside them, as tables. Published in luamemo's GitHub releases (%s).
Gemma is a trademark of Google LLC. luamemo is not made or endorsed by Google.
]]):format(GEMMA.source, GEMMA.revision, RELEASE_PAGE)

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
    GEMMA,
}

--- A listed model by name → entry | nil.
function M.get(name)
    for _, e in ipairs(M.LIST) do
        if e.name == name then return e end
    end
end

--- The listed names, in order, as one text ("a, b"); with `kind`, those of that kind.
function M.names(kind)
    local out = {}
    for _, e in ipairs(M.LIST) do
        if not kind or e.kind == kind then out[#out + 1] = e.name end
    end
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

-- <name>-<revision, 7 hex>: what a listed model's folder, its assets and an unfinished install are called by
local function pinned_name(e) return e.name .. "-" .. e.revision:sub(1, 7) end

--- A listed model's folder: <data dir>/models/<name>-<revision, 7 hex> (another revision installs beside it).
function M.dir(e) return M.root() .. "/" .. pinned_name(e) end

--- A listed model's file as an asset of the models release: <name>-<revision, 7 hex>-<file>.
function M.asset_name(e, f) return pinned_name(e) .. "-" .. f.name end

--- The URL of a listed model's file in luamemo's releases.
function M.asset_url(e, f)
    return ("%s/releases/download/%s/%s"):format(M.REPO_URL, M.RELEASE, M.asset_name(e, f))
end

--- Is a listed model installed? → its folder | nil, why. Every file's size is checked; with opts.verify every
--- file's SHA-256 too (memo model status and install pay that: every file read, 30 MB for potion-base-8M, 1.9 GB and
--- some seconds for gemma-4-E2B).
function M.installed(e, opts)
    local refusal = util.data_dir_refusal()
    if refusal then return nil, "no place for models: " .. refusal end
    local dir = M.dir(e)
    if not util.is_dir(dir) then return nil, "not installed — memo model install " .. e.name end
    local ok, why = M.check(e, dir, opts)
    if not ok then return nil, why .. " — reinstall: memo model install " .. e.name end
    return dir
end

-- Is `dir`'s file of that name the listed file f: its size, and its SHA-256 with `verify`? → true | nil, why
local function is_listed(f, dir, verify)
    local path = dir .. "/" .. f.name
    local size = util.file_size(path)
    if size ~= f.size then
        return nil, ("%s is %s, not the listed %d bytes"):format(path, size and (size .. " bytes") or "missing", f.size)
    end
    if verify and require("luamemo.fetch").sha256_file(path) ~= f.sha256 then
        return nil, ("%s differs from the listed file (SHA-256)"):format(path)
    end
    return true
end

--- Does DIR hold the listed entry's files: each one's size, and its SHA-256 with opts.verify? → true | nil, the
--- first file that doesn't (installed copies, and the release's assets before they are staged).
function M.check(e, dir, opts)
    for _, f in ipairs(e.files) do
        local ok, why = is_listed(f, dir, opts and opts.verify)
        if not ok then return nil, why end
    end
    return true
end

--- Is what a model setting names a path? With a "/" it is; without one it is a name. A name is never looked for in the
--- working directory: a file or folder a project brings along could otherwise stand in for the model the user named.
--- (Not asked about a .gguf: luamemo.llm takes that for a file's name, with or without a "/".)
function M.is_path(spec) return spec:find("/", 1, true) ~= nil end

--- What a model setting names → the folder, and the listed entry when it is one | nil, why. A listed name must be
--- installed, and of the kind the setting is for; a path (is_path) is a folder's, used as it is (the user's own
--- model).
function M.resolve(spec, kind)
    if type(spec) ~= "string" or spec == "" then return nil, "no model named" end
    local e = M.get(spec)
    if e then
        if e.kind ~= kind then
            return nil, ("%s is a %s model, not a %s one (%s)"):format(spec, e.kind, kind, M.names(kind))
        end
        local dir, why = M.installed(e)
        if not dir then return nil, spec .. ": " .. why end
        return dir, e
    end
    if M.is_path(spec) then
        if not util.is_dir(spec) then return nil, spec .. " is not a folder" end
        return spec, nil
    end
    return nil, ("%s is neither a %s model luamemo lists (%s) nor a path (one here: ./%s)"):format(spec, kind,
        M.names(kind), spec)
end

-- rm -rf, only of a folder directly under the models root.
local function remove_tree(path) return util.remove_under(M.root(), path) end
M._remove_tree = remove_tree   -- (tests)

-- The folder an install gathers a model's files in: the same one each time, so the next install goes on where one was
-- cut short. A file has its own name there once its SHA-256 was right, <file>.part until then.
local function stage_dir(e) return ("%s/.%s.part"):format(M.root(), pinned_name(e)) end

--- What an install of a listed model that was cut short has left → bytes, its folder | nil: nothing.
function M.unfinished(e)
    local stage, n = stage_dir(e), 0
    for _, f in ipairs(e.files) do
        n = n + (util.file_size(stage .. "/" .. f.name) or util.file_size(stage .. "/" .. f.name .. ".part") or 0)
    end
    if n > 0 then return n, stage end
end

-- The NOTICE beside a model's files → true | nil, why
local function write_notice(e, stage)
    local f, err = io.open(stage .. "/NOTICE", "wb")
    if not f then return nil, err end
    local written, werr = f:write(e.notice)
    local closed, cerr = f:close()   -- (a full disk may show only here)
    if not (written and closed) then return nil, werr or cerr end
    return true
end

-- e's files into `stage`: those `right` names (file → true) from the installed copy `dir`, as a second name for the same
-- file; those already there kept; the others downloaded → true | nil, why (a file that is not the listed one is gone
-- then: fetch.get)
local function gather(e, stage, dir, right, say, progress)
    local linked = {}
    for _, f in ipairs(e.files) do
        local path = stage .. "/" .. f.name
        if right[f.name] and util.exec_ok(os.execute(("ln -f %s %s 2>/dev/null"):format(
            util.shell_quote(dir .. "/" .. f.name), util.shell_quote(path)))) then
            linked[f.name] = true
            os.remove(path .. ".part")
        end
    end
    local missing, free = M.size(e) - (M.unfinished(e) or 0), util.free_bytes(M.root())
    if free and free < missing then
        return nil, ("not enough room on the disk: %s to download, %s free in %s"):format(util.size_text(missing),
            util.size_text(free), M.root())
    end
    for _, f in ipairs(e.files) do
        if not linked[f.name] and not is_listed(f, stage, true) then
            local path, url = stage .. "/" .. f.name, M.asset_url(e, f)
            local part = path .. ".part"
            local had = util.file_size(part) or 0
            say(("downloading %s (%s%s)"):format(url, util.size_text(f.size),
                had > 0 and ", going on after " .. util.size_text(had) or ""))
            local ok, why = require("luamemo.fetch").get(url, path, f.sha256,
                { part = part, size = f.size, progress = progress })
            if not ok then return nil, f.name .. ": " .. why end
        end
    end
    local ok, why = write_notice(e, stage)
    if not ok then return nil, "couldn't write its NOTICE: " .. tostring(why) end
    return true
end

-- `stage` becomes the model's folder → true | nil, why. A damaged copy goes aside first: rename never lands on a
-- folder that has files.
local function put_in_place(e, stage, dir)
    local old
    if util.is_dir(dir) then
        old = ("%s/.%s.old-%s"):format(M.root(), e.name, util.random_hex(4))
        if not os.rename(dir, old) then return nil, "couldn't move the old copy aside: " .. dir end
    end
    local ok, err = os.rename(stage, dir)
    if not ok then
        if old then os.rename(old, dir) end
        return nil, "couldn't put it in place: " .. tostring(err)
    end
    if old then remove_tree(old) end
    return true
end

-- M.install's work, while it holds the lock → the model's folder | nil, why
local function install_alone(e, dir, opts)
    local right, whole = {}, true
    for _, f in ipairs(e.files) do
        right[f.name] = is_listed(f, dir, true)
        whole = whole and right[f.name]
    end
    if whole then return dir end
    local stage = stage_dir(e)
    util.private_dir(stage)
    local ok, err = gather(e, stage, dir, right, opts.say or function(_) end, opts.progress)
    if ok then ok, err = put_in_place(e, stage, dir) end
    if ok then return dir end
    os.remove(stage)   -- (a folder goes only when it is empty)
    local left = M.unfinished(e)
    return nil, err .. " — not installed" .. (left and ("; the %s that arrived are kept, and the same command goes on "
        .. "with them"):format(util.size_text(left)) or "")
end

--- Download a listed model, check every file, put the folder in place. → its folder | nil, why. An installed copy
--- whose sizes and checksums are right is kept; a damaged one is replaced (a new folder, renamed in; its files that are
--- right are used again). What has arrived when a download breaks off is kept, and the next install goes on with it. One
--- install at a time (<root>/.lock, which its downloads hold too).
function M.install(name, opts)
    opts = opts or {}
    local e = M.get(name)
    if not e then return nil, ("%s is not a model luamemo lists (%s)"):format(tostring(name), M.names()) end
    local refusal = util.data_dir_refusal()
    if refusal then return nil, "no place to install it: " .. refusal .. " — fix that first" end
    util.private_dir(util.data_dir())
    util.private_dir(M.root())
    local filelock = require("luamemo.filelock")
    -- (its children hold it too: when only this process is killed, its curl goes on writing the part)
    local lock, why = filelock.take(M.root() .. "/.lock", { children = true })
    if not lock then
        local dir = M.installed(e, { verify = true })   -- (a model that is there needs no lock)
        if dir then return dir end
        return nil, why
            or "another memo model install, or the download of one that was ended, is running: wait until it is done"
    end
    local ran, dir, err = pcall(install_alone, e, M.dir(e), opts)
    filelock.release(lock)
    if not ran then error(dir, 0) end
    return dir, err
end

return M
