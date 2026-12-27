-- eval/nn/speed_run.lua — the own engine's G-SPEED runs (plan 7.9): the twin of `llama_ref gen-speed` and
-- `llama_ref embed-speed` (eval/nn/llama_ref.c), with the same arguments, the same computation and the same lines, so
-- eval/nn/speed_bench.lua times both engines alike. It loads the luamemo of the checkout it is in (its own
-- eval/nn/..), so a before/after run (speed_bench --a REPO --b REPO) runs each checkout's own code.
--
--   luajit eval/nn/speed_run.lua gen-speed MODEL IDS N [options]
--       IDS: the prompt as token ids (white space between them). The prompt in one Model:prompt (the logits of its
--       last token), then N greedy steps: the first largest logit, that token stepped; never stops early.
--   luajit eval/nn/speed_run.lua embed-speed MODEL IDS [options]
--       IDS: one text a line, its ids separated by spaces, used as they are; each embedded by bert.lua.
--   Before the timer each computes once (one token of the prompt, then the cache reset; the first text), as
--   llama_ref does: the weights' pages read, the buffers made — what llama.cpp's load does before its timer.
--   options: --threads N (default 1) · --kernels native|exact|pure (default native: the library as it ships; exact: the
--            library computing the pure kernels' bits, on arm64 too — k.exact) · --lib PATH (the native library;
--            default nnkern/build.sh's place) · --ctx N, --kv f16|f32|q8_0 (gen-speed; default 4096 or the file's
--            context if smaller, f16 — llama_ref's defaults)
--
-- stdout, one value a line: "@@ <label> <number>" — gen-speed: prompt_tokens, prompt_ms, prompt_cpu_ms, step_tokens,
-- step_ms, step_cpu_ms; embed-speed: texts, embed_ms, embed_cpu_ms; both rss_kb (the process's peak) — and
-- "@@digest <16 hex>": FNV-1a 64 over the little-endian bytes of what was computed (gen-speed: the N ids as int32,
-- then the logits after the last step as float32; embed-speed: every vector's float32s). CPU = the process's user +
-- system time (every thread) over the timed part (getrusage).
-- Exit: 0 · 1 a failure (named on stderr) · 2 usage.

local repo = (arg[0] or ""):match("^(.*)/eval/nn/[^/]*$") or "."
package.path = repo .. "/?.lua;" .. repo .. "/?/init.lua;" .. package.path

local ffi = require("luamemo.native.loader").ffi
local bit = require("bit")
local gguf = require("luamemo.nn.gguf")
local kernels = require("luamemo.nn.kernels")

local M = {}

local function usage(why)
    io.stderr:write(("speed_run: %s\nusage: luajit eval/nn/speed_run.lua gen-speed MODEL IDS N | embed-speed MODEL IDS"
        .. " [--threads N] [--kernels native|exact|pure] [--lib PATH] [--ctx N] [--kv f16|f32|q8_0]\n"):format(why))
    os.exit(2)
end
local function fail(why) io.stderr:write("speed_run: " .. why .. "\n"); os.exit(1) end

-- (names of their own, redirected to the libc symbols: another module may already have declared clock_gettime with
-- its own struct, and a second declaration of the same name would be refused)
pcall(ffi.cdef, [[
typedef struct { long tv_sec; long tv_nsec; } lm_speed_ts;
int lm_speed_clock_gettime(int clk, lm_speed_ts *ts) __asm__("clock_gettime");
typedef struct { int64_t sec; int32_t usec; int32_t pad; } lm_speed_tv;
typedef struct { lm_speed_tv utime, stime; long maxrss; long rest[13]; } lm_speed_rusage;
int lm_speed_getrusage(int who, lm_speed_rusage *ru) __asm__("getrusage");
]])
-- (struct timeval is 16 bytes on both Linux and macOS, little-endian: tv_usec is read as its low 32 bits, which hold
-- it; RUSAGE_SELF is 0 on both; ru_maxrss is KB on Linux, bytes on macOS)
local MONOTONIC = ffi.os == "OSX" and 6 or 1
local ts, ru = ffi.new("lm_speed_ts[1]"), ffi.new("lm_speed_rusage[1]")
local function now_ms()
    ffi.C.lm_speed_clock_gettime(MONOTONIC, ts)
    return tonumber(ts[0].tv_sec) * 1e3 + tonumber(ts[0].tv_nsec) * 1e-6
end
local function usage_now()
    if ffi.C.lm_speed_getrusage(0, ru) ~= 0 then fail("getrusage failed") end
    local r = ru[0]
    local cpu = tonumber(r.utime.sec + r.stime.sec) * 1e3 + (tonumber(r.utime.usec) + tonumber(r.stime.usec)) * 1e-3
    local rss = tonumber(r.maxrss)
    return cpu, ffi.os == "OSX" and math.floor(rss / 1024) or rss
end
local function cpu_ms() return (usage_now()) end
local function rss_kb() local _, rss = usage_now(); return rss end

-- FNV-1a 64 over 32-bit values' little-endian bytes (llama_ref.c's fnv_u32)
M.FNV_START = 0xcbf29ce484222325ULL
local PRIME = 0x100000001b3ULL
function M.fnv_u32(h, v)
    for i = 0, 3 do h = bit.bxor(h, bit.band(bit.rshift(v, 8 * i), 0xff)) * PRIME end
    return h
end
--- h over n uint32 values at p (a uint32_t pointer)
function M.fnv_words(h, p, n)
    for i = 0, n - 1 do h = M.fnv_u32(h, p[i]) end
    return h
end
function M.hex(h) return bit.tohex(h, 16) end

--- The token ids in `s`, in order (white space between them) → list | nil, why (`what` names their source).
function M.parse_ids(s, what)
    local ids = {}
    for tok in s:gmatch("%S+") do
        local id = tonumber(tok)
        if not id or id ~= math.floor(id) or id < 0 then
            return nil, what .. " holds something that is not an id: " .. tok
        end
        ids[#ids + 1] = id
    end
    return ids
end
--- The same, a list a line; a blank line holds none.
function M.parse_texts(s, what)
    local texts = {}
    for line in s:gmatch("[^\n]+") do
        local ids, why = M.parse_ids(line, what)
        if not ids then return nil, why end
        if #ids > 0 then texts[#texts + 1] = ids end
    end
    return texts
end
-- the file at path through one of the two; an unreadable file, something that is no id or no id at all ends the run
local function read_with(parse, path)
    local f = io.open(path, "rb")
    if not f then fail("cannot open " .. path) end
    local s = f:read("*a"); f:close()
    local list, why = parse(s, path)
    if not list then fail(why) end
    if #list == 0 then fail("IDS is empty") end
    return list
end

local function out(label, v, fmt) io.write(("@@ %s " .. (fmt or "%.3f") .. "\n"):format(label, v)) end

function M.gen_speed(m, ids, n)
    local nv = m.vocab_size
    local function argmax(p)
        local best, bi = p[0], 0
        for i = 1, nv - 1 do local v = p[i]; if v > best then best, bi = v, i end end
        return bi
    end
    m:prompt({ ids[1] }, { logits = "last" }); m:reset()   -- computed once before the timer
    local gen = {}
    local c0, t0 = cpu_ms(), now_ms()
    local logits = m:prompt(ids, { logits = "last" })
    local t1, c1 = now_ms(), cpu_ms()
    for i = 1, n do
        gen[i] = argmax(logits)
        logits = m:step(gen[i])
    end
    local t2, c2 = now_ms(), cpu_ms()
    local h = M.FNV_START
    for i = 1, n do h = M.fnv_u32(h, gen[i]) end
    h = M.fnv_words(h, ffi.cast("const uint32_t *", logits), nv)   -- (the kernels wrote them; read as bits only)
    out("prompt_tokens", #ids, "%d"); out("prompt_ms", t1 - t0); out("prompt_cpu_ms", c1 - c0)
    out("step_tokens", n, "%d"); out("step_ms", t2 - t1); out("step_cpu_ms", c2 - c1)
    out("rss_kb", rss_kb(), "%d")
    io.write("@@digest ", M.hex(h), "\n")
    return gen, h
end

function M.embed_speed(m, texts)
    local dim = m.dim
    local rows = ffi.new("uint32_t[?]", #texts * dim)   -- (copied as bytes, read as bits: no float view of them)
    m:embed(texts[1])                                    -- computed once before the timer
    local c0, t0 = cpu_ms(), now_ms()
    for k, ids in ipairs(texts) do ffi.copy(rows + (k - 1) * dim, m:embed(ids), dim * 4) end
    local t1, c1 = now_ms(), cpu_ms()
    local h = M.fnv_words(M.FNV_START, rows, #texts * dim)
    out("texts", #texts, "%d"); out("embed_ms", t1 - t0); out("embed_cpu_ms", c1 - c0)
    out("rss_kb", rss_kb(), "%d")
    io.write("@@digest ", M.hex(h), "\n")
    return h
end

function M.main(argv)
    local pos, o = {}, { threads = 1, kernels = "native" }
    local i = 1
    while i <= #argv do
        local a = argv[i]
        if a:sub(1, 2) == "--" then
            local v = argv[i + 1]
            if v == nil then usage(a .. " needs a value") end
            if a == "--threads" then o.threads = tonumber(v)
            elseif a == "--kernels" then o.kernels = v
            elseif a == "--lib" then o.lib = v
            elseif a == "--ctx" then o.ctx = tonumber(v)
            elseif a == "--kv" then o.kv = v
            else usage("unknown option " .. a) end
            i = i + 2
        else
            pos[#pos + 1] = a; i = i + 1
        end
    end
    local cmd = pos[1]
    if not ((cmd == "gen-speed" and #pos == 4) or (cmd == "embed-speed" and #pos == 3)) then usage("bad command") end
    if not (o.threads and o.threads >= 1 and o.threads == math.floor(o.threads)) then usage("--threads wants 1 or more") end
    local exact = o.kernels == "exact"
    if exact then o.kernels = "native" end
    if o.kernels ~= "native" and o.kernels ~= "pure" then usage("--kernels is native, exact or pure") end
    local n = cmd == "gen-speed" and tonumber(pos[4])
    if cmd == "gen-speed" and not (n and n >= 1 and n == math.floor(n)) then usage("N wants 1 or more") end

    local g, gerr = gguf.open(pos[2])
    if not g then fail(gerr) end
    local K, kerr = kernels.load({ kernels = o.kernels, path = o.lib })
    if not K then fail(kerr) end
    K.threads(o.threads)
    if exact then K.exact(true) end
    if cmd == "gen-speed" then
        local m, merr = require("luamemo.nn.llama").load(g, { kernels = K, ctx = o.ctx, kv = o.kv })
        if not m then fail(merr) end
        local ids = read_with(M.parse_ids, pos[3])
        if #ids + n > m.ctx then fail("the prompt and N steps do not fit the context") end
        M.gen_speed(m, ids, n)
    else
        local m, merr = require("luamemo.nn.bert").load(g, { kernels = K })
        if not m then fail(merr) end
        M.embed_speed(m, read_with(M.parse_texts, pos[3]))
    end
    return 0
end

-- Run as a script (not when a test requires it), as eval/nn_bench.lua decides it
if arg and arg[0] and (arg[0] == "speed_run.lua" or arg[0]:match("[/\\]speed_run%.lua$")) then os.exit(M.main(arg)) end
return M
