-- luamemo.embedders.native.ffi_shim
-- Shared helpers for the two LuaJIT-FFI callers of gguf_shim.so — the in-process
-- embedder (luamemo.embedders.gguf_ffi) and the sensing generator
-- (luamemo.sensing.generate). Both need to locate + load the same .so; this
-- centralises that so they don't each re-implement path resolution and caching.
--
-- Where the shim is: an explicit override (MEMO_GGUF_SHIM — `memo gguf install` sets it),
-- else <data dir>/native/gguf_shim.so, where gguf/build.sh puts a shim built from source.
-- Never next to this module: which copy of a module loaded must not decide where the
-- library is (0.5.3's MCP server loaded a copy the rock kept beside mcp/, and looked for
-- the .so next to it while build.sh had put it elsewhere).
--
-- Pure at require-time: the library is only loaded by load() (requiring declares the C functions
-- this module looks for). It also gives a loaded model its threads (set_threads), the same rule for both callers, and
-- says what an older shim can't do (too_old).

local M = {}
local util = require("luamemo.util")

-- The directory this module was loaded from.
local function module_dir()
    return (debug.getinfo(1, "S").source:gsub("^@", ""):gsub("[/\\]?ffi_shim%.lua$", ""))
end

--- Where gguf/build.sh puts a shim built from source, and where luamemo looks without an override.
function M.default_path() return util.data_dir() .. "/native/gguf_shim.so" end

--- An explicit override (cfg.gguf_shim_path, MEMO_GGUF_SHIM, MEMO_GEMMA_SHIM) → path | nil.
function M.override(cfg)
    local p = cfg and cfg.gguf_shim_path
    if not (p and p ~= "") then p = os.getenv("MEMO_GGUF_SHIM") end
    if not (p and p ~= "") then p = os.getenv("MEMO_GEMMA_SHIM") end
    return (p and p ~= "") and p or nil
end

--- The shim in force: the override, else the default place.
function M.shim_path(cfg) return M.override(cfg) or M.default_path() end

--- Where build.sh put the shim before 0.5.4: next to this module. Named in messages, never loaded.
function M.legacy_path() return module_dir() .. "/gguf_shim.so" end

--- gguf/build.sh of this install → path | nil, the file and where to get it (prebuilt.shipped).
function M.build_script() return require("luamemo.native.prebuilt").shipped("gguf/build.sh") end

--- build_script(), or — where it can't be found from here — where to get it. One wording for every message.
function M.build_hint()
    local path, where = M.build_script()
    return path or where
end

--- build_script() as a line to paste into a shell: the path, or a comment that says where to get it.
function M.build_command()
    return (M.build_script()) or "gguf/build.sh   # from luamemo's source, " .. require("luamemo.native.prebuilt").REPO_URL
end

--- Why the default place is not used → text | nil. A data directory that depends on the working directory
--- (util.data_dir_refusal) could hold a project's own library, so nothing is loaded from it — nor installed into it
--- (bundle.available). Not when MEMO_GGUF_SHIM is set: an explicit override is the user's choice and is not judged.
function M.refused_place(cfg)
    local why = (not M.override(cfg)) and util.data_dir_refusal()
    if not why then return nil end
    return "the GGUF runtime's place is relative to the working directory (" .. why .. ") — fix HOME or "
        .. "XDG_DATA_HOME, or set MEMO_GGUF_SHIM to the absolute path of gguf_shim.so"
end

--- Why no shim can be loaded, and what to do → text | nil (the shim is there).
function M.missing(cfg)
    local refused = M.refused_place(cfg)
    if refused then return refused end
    local override = M.override(cfg)
    local path = M.shim_path(cfg)
    if util.exists(path) then return nil end
    local build = M.build_hint()
    if override then
        return ("the GGUF runtime is not at %s, the place MEMO_GGUF_SHIM names (it wins over a runtime built from "
            .. "source) — run memo gguf install, or unset it (memo config unset --user MEMO_GGUF_SHIM) and "
            .. "build one: LLAMA_DIR=~/llama.cpp bash %s"):format(path, build)
    end
    local old = util.exists(M.legacy_path()) and M.legacy_path() or nil
    return ("the GGUF runtime is not installed (looked for %s)%s — install the prebuilt one (memo gguf install) "
        .. "or build it: LLAMA_DIR=~/llama.cpp bash %s"):format(path,
        old and ("; one built before luamemo 0.5.4 is at " .. old .. ", where luamemo no longer looks") or "", build)
end

local ffi = require("luamemo.native.loader").ffi
pcall(ffi.cdef, "void lmrt_quiet(int on);")
-- (these two here, for too_old, whichever of the two callers is loaded)
pcall(ffi.cdef, "int lmembed_last_truncated(void * handle);")
pcall(ffi.cdef, "int lmgen_tokens(void * handle, const char * prompt, int * most);")

--- Does the loaded shim have `symbol`? (one built by an older luamemo lacks the newer ones; it still loads)
function M.has(lib, symbol)
    -- (a missing symbol raises on an FFI library and is nil on a plain table — a test's stand-in: both are "no")
    local ok, v = pcall(function() return lib[symbol] end)
    return ok and v ~= nil
end

-- One dlopen handle shared by both callers (it is the same .so). llama.cpp's log is made quiet at once — only its
-- errors reach stderr (lmrt_quiet): a load dumps hundreds of lines, which a memo command would print and an MCP
-- server would send to its client's log. A shim built before lmrt_quiet logs as before.
local _lib
function M.load(cfg)
    if _lib then return _lib end
    local why = M.missing(cfg)
    if why then error(why, 0) end
    _lib = ffi.load(M.shim_path(cfg))
    if M.has(_lib, "lmrt_quiet") then _lib.lmrt_quiet(1) end
    return _lib
end

--- The CPU threads a loaded model computes with: cfg.gguf_threads (MEMO_GGUF_THREADS; inside memo maintain,
--- MEMO_MAINTAIN_THREADS) → n | nil (unset: llama.cpp's own choice).
function M.threads(cfg)
    local n = tonumber(cfg and cfg.gguf_threads) or tonumber(os.getenv("MEMO_GGUF_THREADS") or "")
    return (n and n >= 1) and math.floor(n) or nil
end

--- Give the model behind handle `h` its threads (M.threads), through the shim's `setter` (lmembed_set_threads or
--- lmgen_set_threads) → true when set. Nothing to set, or a shim without the setter: false.
function M.set_threads(lib, setter, h, cfg)
    local n = M.threads(cfg)
    if not n or not M.has(lib, setter) then return false end
    lib[setter](h, n, n)
    return true
end

-- What a shim built by an older luamemo can't do, the oldest first: the function it lacks, and what comes of that. A shim
-- built from source stays in the data directory across upgrades (it was never part of the rock), so it can outlive its
-- luamemo; it still loads, and is used as it is.
M.SINCE = {
    -- (its token buffer held n_ctx tokens, which llama_tokenize leaves empty when the text needs more)
    { "lmembed_last_truncated", "was built before luamemo 0.5.0 and can't embed a text longer than the model's context" },
    -- (it gives llama.cpp a text of any length, and llama.cpp ends the process at one longer than its batch)
    { "lmgen_tokens", "can't count a text's tokens first: a prompt longer than MEMO_GEN_NCTX, or a text to embed longer "
        .. "than a MEMO_GGUF_NCTX that is no multiple of 256, ends the process" },
}

--- All the shim `lib` is too old for, and what to do → text | nil. lib: the loaded one, or a table of what it has; only:
--- a function of SINCE, to be told of that one alone.
function M.too_old(lib, only)
    local lacks = {}
    for _, since in ipairs(M.SINCE) do
        if (only or since[1]) == since[1] and not M.has(lib, since[1]) then lacks[#lacks + 1] = since[2] end
    end
    if #lacks == 0 then return nil end
    return "this GGUF shim " .. table.concat(lacks, "; it ") .. " — rebuild it (gguf/build.sh) or run memo gguf install"
end

return M
