-- eval/tests/test_speed_bench.lua — the G-SPEED harness (eval/nn/speed_bench.lua over eval/nn/speed_run.lua, plan 7.9)
-- on the hermetic fixture models (eval/nn/nn_fixture.lua: a tiny Llama and a tiny BERT, no vocabulary, fed ids), so
-- the tool that guards the engine's speed and output cannot rot unseen:
--   * speed_run's lines: every label, the counts, and a digest that is FNV-1a 64 of what the engine computed (checked
--     against a value pinned from another implementation, and against the engine run here directly); the pure-Lua
--     kernels and the C library give the same digest;
--   * the rules: the paired "how much better", the no-regression flag (median below 0.98 with at most 2 of 5 rounds
--     ahead), the text sets, the CPU pinning;
--   * whole runs: compare mode; before/after with the pure kernels as "after" (much slower: a REGRESSION, exit 4,
--     though the outputs agree); before/after with an engine changed to compute something else (OUTPUTS DIFFER, exit 4);
--   * against llama.cpp, a stand-in script with known times and digests taking its place (CI has no llama.cpp; the real
--     one is run by hand and in the ARM speed job): the gate form, the pairing, --expect-same; and stand-in engines for
--     the rule that a flag must hold twice;
--   * quality_check (plan 7.14: the library as it ships against its exact code): its measures by hand, a run, refusals.
--
--   luajit eval/tests/run.lua --only speed_bench

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("speed bench")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local util = require("luamemo.util")
local q = util.shell_quote
local F = require("eval.nn.nn_fixture")
local SB = require("eval.nn.speed_bench")
local SR = require("eval.nn.speed_run")

local LUA = H.lua_bin()
local base = H.tmp_path("speed_bench")
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(base))))
local files = F.write(base)
local NAT = require("eval.nn.nn_test").native(base)
local LIB = NAT.built and NAT.path or "pure"   -- (no C compiler: the pure kernels serve as "the library")

-- inputs for files with no vocabulary: ids (the Llama's context is 64: a 6-id prompt + 16 steps, a 40-id prompt)
local inputs = base .. "/inputs"
os.execute("mkdir -p " .. q(inputs))
H.write_file(inputs .. "/prompt.txt", "1 5 9 13 17 21\n")
do
    local long = {}
    for i = 1, 40 do long[i] = (i * 7) % 60 end   -- (the quantised Llama's vocabulary is 60, the other's 64)
    H.write_file(inputs .. "/long.txt", table.concat(long, " ") .. "\n")
    local lines = {}
    for t, ids in ipairs(F.BERT_TEXTS) do lines[t] = table.concat(ids, " ") end
    H.write_file(inputs .. "/embed.txt", table.concat(lines, "\n") .. "\n")
end

local function labels(out)
    local v, digest = {}, nil
    for line in out:gmatch("[^\n]+") do
        local k, n = line:match("^@@ (%S+) ([%d%.]+)$")
        if k then v[k] = tonumber(n) end
        digest = line:match("^@@digest (%x+)$") or digest
    end
    return v, digest
end

section("speed_run: its lines and its digest", function()
    check("FNV-1a 64 over little-endian words: the value another implementation gives",
        SR.hex(SR.fnv_u32(SR.fnv_u32(SR.FNV_START, 0x61), 0xdeadbeef)) == "77577f782dca238a",
        SR.hex(SR.fnv_u32(SR.fnv_u32(SR.FNV_START, 0x61), 0xdeadbeef)))
    local digests = {}
    for _, lib in ipairs(NAT.built and { "pure", NAT.path } or { "pure" }) do
        -- (exact: the library's arithmetic as it ships gives other bits on arm64)
        local kopt = lib == "pure" and "--kernels pure" or ("--kernels exact --lib " .. q(lib))
        local out, code = H.sh(("%s eval/nn/speed_run.lua gen-speed %s %s 16 --threads 2 %s"):format(q(LUA),
            q(files.llama), q(inputs .. "/prompt.txt"), kopt))
        local v, d = labels(out)
        local name = lib == "pure" and "pure" or "native"
        check(name .. ": gen-speed ran", code == 0, out)
        check(name .. ": every label, the counts as given", v.prompt_tokens == 6 and v.step_tokens == 16 and v.prompt_ms
            and v.prompt_cpu_ms and v.step_ms and v.step_cpu_ms and v.rss_kb and v.rss_kb > 1000 and d and #d == 16, out)
        digests[#digests + 1] = d
        local eout, ecode = H.sh(("%s eval/nn/speed_run.lua embed-speed %s %s --threads 2 %s"):format(q(LUA),
            q(files.bert), q(inputs .. "/embed.txt"), kopt))
        local ev, ed = labels(eout)
        check(name .. ": embed-speed ran, one text a line", ecode == 0 and ev.texts == #F.BERT_TEXTS and ev.embed_ms
            and ev.embed_cpu_ms and ev.rss_kb and ed and #ed == 16, eout)
        digests[#digests + 1] = ed
    end
    if #digests == 4 then
        check("the C library computes what the pure kernels compute (both digests equal)",
            digests[1] == digests[3] and digests[2] == digests[4], table.concat(digests, " "))
        local out, code = H.sh(("%s eval/nn/speed_run.lua gen-speed %s %s 16 --threads 2 --lib %s"):format(q(LUA),
            q(files.llama), q(inputs .. "/prompt.txt"), q(NAT.path)))
        local _, d = labels(out)
        check("the library as it ships: it ran" .. (NAT.fast and " (its fast path)" or ", the same digest"),
            code == 0 and d ~= nil and (NAT.fast or d == digests[1]), out)
        out, code = H.sh(("%s eval/nn/speed_run.lua gen-speed %s %s 16 --kernels fast 2>&1"):format(q(LUA), q(files.llama),
            q(inputs .. "/prompt.txt")))
        check("--kernels with a kind there is not: a usage error naming those there are", code == 2
            and out:find("native, exact or pure", 1, true), out)
    end
    -- the digest is of what the engine computes: the same greedy run done here, hashed here
    local gguf, kernels, llama = require("luamemo.nn.gguf"), require("luamemo.nn.kernels"), require("luamemo.nn.llama")
    local m = assert(llama.load(assert(gguf.open(files.llama)), { kernels = assert(kernels.load({ kernels = "pure" })) }))
    local ids, h = { 1, 5, 9, 13, 17, 21 }, SR.FNV_START
    local logits = m:prompt(ids, { logits = "last" })
    for _ = 1, 16 do
        local best, bi = logits[0], 0
        for i = 1, m.vocab_size - 1 do if logits[i] > best then best, bi = logits[i], i end end
        h = SR.fnv_u32(h, bi)
        logits = m:step(bi)
    end
    local bits = ffi.new("uint32_t[?]", m.vocab_size)
    ffi.copy(bits, logits, m.vocab_size * 4)
    h = SR.fnv_words(h, bits, m.vocab_size)
    check("gen-speed's digest: the 16 greedy ids, then the last logits' bits", SR.hex(h) == digests[1], SR.hex(h))
    local b = assert(require("luamemo.nn.bert").load(assert(gguf.open(files.bert)),
        { kernels = assert(kernels.load({ kernels = "pure" })) }))
    local rows = ffi.new("uint32_t[?]", #F.BERT_TEXTS * b.dim)
    for t, ids in ipairs(F.BERT_TEXTS) do ffi.copy(rows + (t - 1) * b.dim, b:embed(ids), b.dim * 4) end
    local eh = SR.hex(SR.fnv_words(SR.FNV_START, rows, #F.BERT_TEXTS * b.dim))
    check("embed-speed's digest: every text's vector, in order", eh == digests[2], eh)
    -- --kv: the kind of cache reaches the engine (the quantised Llama, whose heads of 64 values fit Q8_0's blocks)
    local by_kv = {}
    for _, kv in ipairs({ "f16", "q8_0" }) do
        local kout, kcode = H.sh(("%s eval/nn/speed_run.lua gen-speed %s %s 4 --kv %s %s"):format(q(LUA), q(files.quants),
            q(inputs .. "/prompt.txt"), kv, LIB == "pure" and "--kernels pure" or "--lib " .. q(LIB)))
        by_kv[kv] = select(2, labels(kout))
        check("gen-speed with --kv " .. kv .. " ran", kcode == 0 and by_kv[kv] ~= nil, kout)
    end
    check("a K in Q8_0 computes other bits than one in F16", by_kv.f16 ~= by_kv.q8_0, by_kv.f16)
    -- --ctx is a limit, not a cost (plan 7.12): the same run with room for 64 positions and for 131,072 gives the same
    -- digest, and the whole process's peak memory differs by no more than what is left of the noise between two runs.
    -- The big cache spans 16 MB (and the attention's scratch hundreds): touched, zeroed or read, it would show.
    for _, lib in ipairs(NAT.built and { "pure", NAT.path } or { "pure" }) do
        local kopt = lib == "pure" and "--kernels pure" or ("--lib " .. q(lib))
        local name = lib == "pure" and "pure" or "native"
        local rss, dig = {}, {}
        for i, ctx in ipairs({ 64, 131072 }) do
            local cout, ccode = H.sh(("%s eval/nn/speed_run.lua gen-speed %s %s 16 --threads 2 --ctx %d %s"):format(q(LUA),
                q(files.llama), q(inputs .. "/prompt.txt"), ctx, kopt))
            local v, d = labels(cout)
            check(("%s: gen-speed with --ctx %d ran"):format(name, ctx), ccode == 0 and v.rss_kb ~= nil, cout)
            rss[i], dig[i] = v.rss_kb or 0, d
        end
        check(name .. ": a context of 131,072 computes what one of 64 computes", dig[1] ~= nil and dig[1] == dig[2],
            tostring(dig[1]) .. " " .. tostring(dig[2]))
        check(name .. ": … and its peak memory is within 4 MB", math.abs(rss[2] - rss[1]) < 4096,
            ("%d KB, %d KB"):format(rss[1], rss[2]))
    end
    -- refusals
    local out, code = H.sh(("%s eval/nn/speed_run.lua gen-speed %s %s 60 --kernels pure"):format(q(LUA), q(files.llama),
        q(inputs .. "/prompt.txt")))
    check("a prompt and steps beyond the context are refused", code == 1 and out:find("do not fit", 1, true), out)
    out, code = H.sh(("%s eval/nn/speed_run.lua gen-speed %s %s 0"):format(q(LUA), q(files.llama), q(inputs .. "/prompt.txt")))
    check("N of 0 is a usage error", code == 2, out)
    out, code = H.sh(("%s eval/nn/speed_run.lua embed-speed %s %s --kernels pure"):format(q(LUA), q(files.bert),
        q(inputs .. "/prompt.txt") .. "x"))
    check("a missing input fails, named", code == 1 and out:find("cannot open", 1, true), out)
end)

section("the rules: paired ratios, the regression flag, text sets, pinning", function()
    local p = SB.paired({ 10, 10, 10, 10, 10 }, { 9, 9, 9, 9, 9 }, true)
    check("more is better: other / ref", math.abs(p.median - 0.9) < 1e-12 and p.ahead == 0 and p.n == 5, p.median)
    p = SB.paired({ 10, 10, 10, 10, 10 }, { 8, 8, 8, 8, 8 }, false)
    check("less is better: ref / other (8 ms against 10 is 1.25 better)", math.abs(p.median - 1.25) < 1e-12 and p.ahead == 5)
    local function flag(r) return SB.flagged(SB.paired({ 1, 1, 1, 1, 1 }, r, true)) end
    check("below 0.98 with no round ahead: flagged", flag({ 0.9, 0.95, 0.97, 0.9, 0.96 }))
    check("below 0.98 with 2 rounds ahead: flagged", flag({ 0.97, 0.97, 0.97, 1.01, 1.02 }))
    check("a median at 0.98 is not flagged", not flag({ 0.98, 0.98, 0.98, 0.9, 0.9 }))
    check("a median above 0.98 is not flagged", not flag({ 0.99, 0.99, 0.99, 0.5, 0.5 }))
    -- (of 6 rounds the median lies between the 3rd and the 4th: only there can it be low with 3 rounds ahead)
    p = SB.paired({ 1, 1, 1, 1, 1, 1 }, { 0.9, 0.9, 0.9, 1.01, 1.01, 1.01 }, true)
    check("6 rounds, 3 of them ahead: not flagged, however low the median", p.median < 0.98 and p.ahead == 3
        and not SB.flagged(p), p.median)
    -- text sets: short lines of 6–38 ids (the first 100), long pieces of 198–254 ids (the first 25), [CLS] … [SEP]
    local tok = { cls_id = 101, sep_id = 102 }
    function tok.ids(_, line) local ids = {}; for w in line:gmatch("%S+") do ids[#ids + 1] = #w end; return ids end
    local lines = { "a b c d e", "a b c d e f" }   -- 5 words (too short), 6 words (short)
    for _ = 1, 40 do lines[#lines + 1] = string.rep("w ", 50) end   -- 50 ids each: four lines make a long piece
    local sets = SB.text_sets(tok, table.concat(lines, "\n"))
    local short, long = sets[1].texts, sets[2].texts
    check("short: lines of 6–38 ids, wrapped", sets[1].name == "short" and #short == 1 and #short[1] == 8
        and short[1][1] == 101 and short[1][8] == 102, #short)
    -- (every line's ids gather, the short ones too: the first piece is 5 + 6 + 4 × 50 = 211 ids, then 200 each)
    check("long: a piece once 198 ids gathered, wrapped", sets[2].name == "long" and #long == 10 and #long[1] == 213
        and #long[2] == 202 and long[1][1] == 101 and long[1][213] == 102, #long .. " " .. tostring(long[1] and #long[1]))
    lines = {}
    for _ = 1, 30 do lines[#lines + 1] = string.rep("w ", 300) end   -- 300 ids a line: cut to 254
    long = SB.text_sets(tok, table.concat(lines, "\n"))[2].texts
    check("long: at most 25 pieces of at most 254 ids", #long == 25 and #long[1] == 256, #long)
    -- pinning: one CPU a core, core 0 left out while the count allows
    local cores = { 0, 2, 4, 6, 8, 10 }
    check("auto pinning: 1 thread on the second core", SB.auto_cpus(cores, 1) == "2")
    check("auto pinning: 4 threads", SB.auto_cpus(cores, 4) == "2,4,6,8")
    check("auto pinning: every core", SB.auto_cpus(cores, 6) == "0,2,4,6,8,10")
    check("more threads than cores: not pinned", SB.auto_cpus(cores, 7) == nil and SB.auto_cpus(nil, 1) == nil)
    local found = SB.core_cpus()
    check("this machine's cores read, or nil where there is no topology", found == nil or (#found >= 1 and type(found[1]) == "number"))
end)

section("speed_models: the pinned files", function()
    local SM = require("eval.nn.speed_models")
    local ok_pins, names = true, {}
    for _, m in ipairs(SM.MODELS) do
        ok_pins = ok_pins and m.sha256:match("^%x+$") and #m.sha256 == 64 and m.rev:match("^%x+$") and #m.rev == 40
            and m.size > 0 and (m.kind == "llama" or m.kind == "bert") and SM.url(m):match("^https://") ~= nil
        names[m.name] = (names[m.name] or 0) + 1
    end
    local dup = false
    for _, n in pairs(names) do dup = dup or n > 1 end
    check("every pin: a SHA-256, a full revision, a size, a kind, an https source; no name twice", ok_pins and not dup)
    local dir = base .. "/models"
    os.execute("mkdir -p " .. q(dir))
    H.write_file(dir .. "/" .. SM.MODELS[1].file, "not the model")
    local out, code = H.sh(("%s eval/nn/speed_models.lua fetch %s %s 2>&1"):format(q(LUA), q(dir), SM.MODELS[1].name))
    check("a file in DIR that is not the pinned one is refused, not used", code == 1 and out:find("is not the pinned file", 1, true), out)
    out, code = H.sh(("%s eval/nn/speed_models.lua flags /m %s %s"):format(q(LUA), SM.MODELS[1].name, "minilm-q8_0"))
    check("flags: speed_bench's arguments for the files named", code == 0
        and out:find("--llama " .. SM.MODELS[1].name .. "=/m/" .. SM.MODELS[1].file, 1, true)
        and out:find("--bert minilm-q8_0=/m/all-MiniLM-L6-v2-Q8_0.gguf", 1, true), out)
    out, code = H.sh(("%s eval/nn/speed_models.lua fetch /m nope 2>&1"):format(q(LUA)))
    check("an unlisted name is a usage error", code == 2 and out:find("no listed model nope", 1, true), out)
end)

local function bench(args)
    return H.sh(("NN_BENCH_LOAD=0.1 %s eval/nn/speed_bench.lua %s 2>&1"):format(q(LUA), args))
end
local common = ("--llama fx=%s --bert fx=%s --inputs %s --steps 16 --threads 1 --pin none --timeout 120"):format(
    q(files.llama), q(files.bert), q(inputs))

section("a whole run: compare mode", function()
    local json_out = base .. "/compare.json"
    local out, code = bench(("%s --lib %s --out %s"):format(common, q(LIB), q(json_out)))
    check("it ran", code == 0, out)
    check("one table a kind", out:find("### step fx", 1, true) and out:find("### prompt fx", 1, true)
        and out:find("### embed fx, ids", 1, true), out)
    check("every metric named, which way is better", out:find("tok/s ↑", 1, true) and out:find("short prompt tok/s ↑", 1, true)
        and out:find("CPU ms/token ↓", 1, true) and out:find("ms/text ↓", 1, true) and out:find("RSS MB ↓", 1, true), out)
    local r = require("luamemo.json").decode(H.slurp(json_out) or "{}")
    check("the JSON holds every group, with every round's values and the digest", r.groups and #r.groups == 3
        and #r.groups[1].values.ours["tok/s"] == 5 and r.groups[1].digests.ours and #r.groups[1].digests.ours == 16, out)
    local o2, c2 = bench(common .. " --expect-same")
    check("--expect-same without llama.cpp is a usage error", c2 == 2 and o2:find("needs --llama-ref", 1, true), o2)
    local kv_json = base .. "/kv.json"
    local ko, kc = bench(("--llama fx=%s --kv q8_0 --kinds step --steps 4 --threads 1 --lib %s --inputs %s --pin none "
        .. "--force --out %s"):format(q(files.quants), q(LIB), q(inputs), q(kv_json)))
    local kr = require("luamemo.json").decode(H.slurp(kv_json) or "{}")
    check("--kv q8_0: the run is labelled with it", kc == 0 and ko:find("KV q8_0", 1, true) and kr.groups
        and kr.groups[1].set == "KV q8_0", ko)
    ko, kc = bench(("--llama fx=%s --kv q4_0"):format(q(files.quants)))
    check("--kv with a kind there is not: a usage error naming those there are", kc == 2
        and ko:find("f16, f32, q8_0", 1, true), ko)
    local o3, c3 = bench(("--llama fx=%s --rounds 3"):format(q(files.llama)))
    check("fewer than 5 rounds is refused", c3 == 2, o3)
end)

-- a stand-in for llama_ref: the lines it would print, their times fixed (by thread count and flash attention), their
-- digest the one given for "off". Its best thread count is 2 with flash attention off and 1 with it on, so a gate form
-- that takes one engine's count for both, or the slowest, gives other numbers.
local function stand_in(path, step_digest, embed_digest)
    H.write_file(path, ([[#!/bin/sh
cmd=$1; shift
while [ $# -gt 0 ]; do
    case "$1" in --threads) t=$2; shift ;; --fa) fa=$2; shift ;; esac
    shift
done
case "$fa$t" in off1) ms=40 cpu=30 rss=2048 ;; off2) ms=20 cpu=36 rss=4096 ;; on1) ms=10 cpu=8 rss=8192 ;; on2) ms=80 cpu=90 rss=1024 ;; esac
if [ "$cmd" = gen-speed ]; then
    printf '@@ prompt_tokens 6\n@@ prompt_ms %%s\n@@ prompt_cpu_ms %%s\n@@ step_tokens 16\n@@ step_ms %%s\n@@ step_cpu_ms %%s\n' $ms $cpu $ms $cpu
    d=%s
else
    printf '@@ texts 8\n@@ embed_ms %%s\n@@ embed_cpu_ms %%s\n' $ms $cpu
    d=%s
fi
[ "$fa" = off ] || d=00000000000000aa
printf '@@ rss_kb %%s\n@@digest %%s\n' $rss $d
]]):format(step_digest, embed_digest))
    assert(os.execute("chmod +x " .. q(path)))
end

section("a whole run: against llama.cpp (a stand-in with known times)", function()
    local ref, json_out = base .. "/llama_ref", base .. "/vs.json"
    local args = common:gsub("%-%-threads 1", "--threads 1,2") .. (" --kinds step,embed --lib %s --llama-ref %s --out %s"):format(
        q(LIB), q(ref), q(json_out))
    local decode = require("luamemo.json").decode
    -- first with digests nothing computes: differs, which only --expect-same makes a failure
    stand_in(ref, "00000000000000bb", "00000000000000cc")
    local out, code = bench(args)
    check("other outputs than llama.cpp's: named, not a failure without --expect-same", code == 0
        and out:find("outputs that differ from llama.cpp off (not checked: no --expect-same)", 1, true)
        and out:find("t1: ours differs from off", 1, true) and not out:find("OUTPUTS DIFFER", 1, true), out)
    local r = decode(H.slurp(json_out) or "{}")
    local dig = {}
    for _, g in ipairs(r.groups or {}) do dig[g.kind] = g.digests.ours end
    check("the JSON names every group's variants", r.groups and #r.groups == 4 and #r.groups[1].variants == 3, out)
    if not (dig.step and dig.embed) then return end
    -- the gate form from the JSON's own rounds: each engine at its best thread count, > 1 where ours is faster
    local function med(g, name, metric) return require("eval.nn_bench").summarise(g.values[name][metric]).median end
    for _, case in ipairs({ { "step", "tok/s", "CPU ms/token", true }, { "embed", "ms/text", "CPU ms/text", false } }) do
        local kind, main, cpu, more = case[1], case[2], case[3], case[4]
        local by_t = {}
        for _, g in ipairs(r.groups) do if g.kind == kind then by_t[g.threads] = g end end
        local a, b = med(by_t[1], "ours", main), med(by_t[2], "ours", main)
        local og = by_t[(more and b > a or not more and b < a) and 2 or 1]
        for _, ref_at in ipairs({ { "off", 2 }, { "on", 1 } }) do
            local n, rg = ref_at[1], by_t[ref_at[2]]
            local ours, theirs = med(og, "ours", main), med(rg, n, main)
            local want = ("%s t%d "):format(n, ref_at[2])
            local tail = ("→ speed %.3f, %s %.2f, RSS %.2f"):format(more and ours / theirs or theirs / ours, cpu,
                med(og, "ours", cpu) / med(rg, n, cpu), med(og, "ours", "RSS MB") / med(rg, n, "RSS MB"))
            local found = false
            for line in out:gmatch("gate form[^\n]+") do
                local at = line:find(want, 1, true)
                found = found or (at ~= nil and line:find(tail, at, true) ~= nil)
            end
            check(("%s: the gate form against %s (its best count, %d)"):format(kind, n, ref_at[2]), found, want .. tail .. "\n" .. out)
        end
        local p = by_t[1].compare.ours[main]
        check(kind .. ": ours vs off is paired as how much better ours is",
            math.abs(p.median / (more and med(by_t[1], "ours", main) / med(by_t[1], "off", main)
                or med(by_t[1], "off", main) / med(by_t[1], "ours", main)) - 1) < 1e-9, p.median)
    end
    -- the digests ours computes: the same output; then one of the two wrong under --expect-same
    stand_in(ref, dig.step, dig.embed)
    out, code = bench(args .. " --expect-same")
    check("--expect-same with llama.cpp's outputs: exit 0, said", code == 0 and out:find("ours = off", 1, true)
        and not out:find("differ", 1, true), out)
    stand_in(ref, dig.step, "00000000000000cc")
    out, code = bench(args .. " --expect-same")
    check("--expect-same with one kind's output other: exit 4, that kind named", code == 4
        and out:find("OUTPUTS DIFFER", 1, true) and out:find("embed fx, ids t1", 1, true)
        and not out:find("step fx t1: ours", 1, true), out)
end)

-- Two checkouts whose speed_run.lua is a stand-in printing fixed times: "after" is slow at its steps in its first
-- `rounds` runs, at its prompt in the rest (or at its steps throughout).
section("a flag must hold twice to be a regression (stand-in engines with known times)", function()
    local function engine(name, body)
        local dir = base .. "/" .. name
        assert(os.execute("mkdir -p " .. q(dir .. "/eval/nn")))
        H.write_file(dir .. "/eval/nn/speed_run.lua", body)
        return dir
    end
    local lines = 'print(("@@ prompt_tokens 6\\n@@ prompt_ms %d\\n@@ prompt_cpu_ms 10\\n@@ step_tokens 16\\n@@ step_ms %d\\n'
        .. '@@ step_cpu_ms 10\\n@@ rss_kb 1024\\n@@digest 00000000000000aa"):format(prompt, step))\n'
    local function after(name, once)
        local count = base .. "/" .. name .. ".count"
        return engine(name, ([[
local f = io.open(%q, "a+"); f:write("x"); f:seek("set"); local run = #f:read("*a"); f:close()
local first = run <= 5
local step, prompt = %s, %s
]]):format(count, once and "first and 20 or 10" or "20", once and "first and 10 or 20" or "10") .. lines), count
    end
    local A = engine("even", "local step, prompt = 10, 10\n" .. lines)
    local one = ("--llama fx=%s --inputs %s --kinds step --steps 16 --threads 1 --pin none --force"):format(q(files.llama), q(inputs))
    local B, count = after("once", true)
    local out, code = bench(("%s --a %s --b %s"):format(one, q(A), q(B)))
    check("the flagged group was measured again", #(H.slurp(count) or "") == 10 and out:find("again (flagged)", 1, true), out)
    check("a metric flagged only the first time, another only the second: no regression, exit 0", code == 0
        and not out:find("REGRESSION", 1, true) and out:find("| flagged |", 1, true), out)
    out, code = bench(("%s --a %s --b %s"):format(one, q(A), q((after("twice", false)))))
    check("flagged both times: a regression, exit 4, that metric only", code == 4
        and out:find("step fx t1: tok/s 0.500 (0/5 ahead), before that 0.500", 1, true)
        and not out:find("t1: short prompt", 1, true), out)
end)

section("--lib: what each form runs", function()
    for _, case in ipairs({
        { nil, "" }, { "pure", " --kernels pure" }, { "exact", " --kernels exact" },
        { "/p/nnkern.so", " --lib " .. q("/p/nnkern.so") },
        { "exact:/p/nnkern.so", " --kernels exact --lib " .. q("/p/nnkern.so") },
    }) do
        local cmd = SB.ours_cmd("R", case[1], "gen-speed", "m.gguf", "ids.txt", 16, 2, nil)
        check(("%s → speed_run%s"):format(tostring(case[1]), case[2]), cmd == ("%s %s gen-speed %s %s 16 --threads 2%s"):format(
            q(SB.LUA), q("R/eval/nn/speed_run.lua"), q("m.gguf"), q("ids.txt"), case[2]), cmd)
    end
    if not NAT.built then io.write("[SKIP] --kernels exact: no C compiler, nnkern not built\n"); return end
    -- and speed_run takes them: the exact library's digest is the pure kernels', with the library it finds itself too
    local function digest(args)
        local out, code = H.sh(("XDG_DATA_HOME=%s %s eval/nn/speed_run.lua gen-speed %s %s 4 %s 2>&1"):format(
            q(base .. "/data"), q(LUA), q(files.llama), q(inputs .. "/prompt.txt"), args))
        return code == 0 and out:match("@@digest (%x+)") or out
    end
    local pure = digest("--kernels pure")
    check("--kernels exact, with and without --lib: the pure kernels' digest", #pure == 16
        and digest("--kernels exact") == pure and digest("--kernels exact --lib " .. q(NAT.path)) == pure, pure)
end)

section("a whole run: before / after", function()
    if not NAT.built then io.write("[SKIP] before/after: no C compiler, nnkern not built\n"); return end
    -- the pure kernels as "after": the exact library's output, far slower — flagged, measured again, a regression
    local out, code = bench(("%s --kinds step --a . --a-lib %s --b . --b-lib pure"):format(common, q("exact:" .. NAT.path)))
    check("a slower engine is a regression: exit 4", code == 4, out)
    check("…named, after a second measurement", out:find("REGRESSION", 1, true) and out:find("again (flagged)", 1, true), out)
    check("…while its output is the same", not out:find("OUTPUTS DIFFER", 1, true) and out:find("after = before", 1, true), out)
    -- an engine that computes something else: a checkout whose llama.lua steps the next token instead
    local alt = base .. "/alt"
    assert(os.execute(("mkdir -p %s/eval/nn && cp -r luamemo %s/ && cp eval/nn/speed_run.lua %s/eval/nn/"):format(
        q(alt), q(alt), q(alt))))
    local src = H.slurp(alt .. "/luamemo/nn/llama.lua")
    local changed, n = src:gsub("one%[1%] = token\n", "one[1] = (token + 1) %% self.vocab_size\n")
    check("the changed checkout was made (one line of llama.lua)", n == 1)
    H.write_file(alt .. "/luamemo/nn/llama.lua", changed)
    local o2, c2 = bench(("%s --kinds step --a . --a-lib %s --b %s --b-lib %s"):format(common, q(NAT.path), q(alt), q(NAT.path)))
    check("an engine that computes otherwise fails: exit 4, OUTPUTS DIFFER", c2 == 4 and o2:find("OUTPUTS DIFFER", 1, true), o2)
    local o3, c3 = bench(("%s --a . --b %s"):format(common, q(base)))
    check("a checkout without speed_run.lua is refused", c3 == 2 and o3:find("has no eval/nn/speed_run.lua", 1, true), o3)
end)

section("quality_check: the library as it ships against its exact code", function()
    local QC = require("eval.nn.quality_check")
    -- the measures by hand: 3 rows over 2 tokens; the text's next ids 1, 0; p of each e^v / Σ
    local ids = { 0, 1, 0 }
    local a = ffi.new("float[6]", { 0, math.log(3), math.log(3), 0, 0, 1 })   -- p(next) 3/4, 3/4
    local c = QC.compare_logits(a, a, ids, 2)
    check("the same logits: perplexity 4/3 by hand, every top token the same", c.ok and c.same and c.top == 1
        and math.abs(c.perplexity[1] - 4 / 3) < 1e-6 and c.perplexity[2] == c.perplexity[1], c.perplexity[1])
    local b = ffi.new("float[6]", { 0, math.log(3), math.log(3), 0, 1, 0 })   -- (the last row: no next id, another top)
    c = QC.compare_logits(a, b, ids, 2)
    check("one top token of three another: the perplexity equal, the share 2/3, refused", not c.ok and not c.same
        and math.abs(c.top - 2 / 3) < 1e-9 and c.perplexity[2] == c.perplexity[1], c.top)
    b = ffi.new("float[6]", { 0, math.log(2.9), math.log(3), 0, 0, 1 })
    c = QC.compare_logits(a, b, ids, 2)
    check("every top token the same, the perplexity 0.4 % up: held", c.ok and c.top == 1 and c.perplexity[2] > c.perplexity[1])
    b = ffi.new("float[6]", { 0, math.log(2), math.log(3), 0, 0, 1 })
    check("6 % up: refused", not QC.compare_logits(a, b, ids, 2).ok)
    for i = 0, 5 do
        b = ffi.new("float[6]"); ffi.copy(b, a, 24); b[i] = 0 / 0
        local up = ffi.new("float[6]"); ffi.copy(up, a, 24); up[i] = -math.huge
        c = QC.compare_logits(a, b, ids, 2)
        check(("a NaN as value %d, or −infinity in both: refused, and said"):format(i), not c.ok and not c.finite
            and not QC.compare_logits(b, a, ids, 2).ok and not QC.compare_logits(up, up, ids, 2).ok)
    end
    -- three unit vectors in the plane at 0°, 30° and 70°, then the middle one moved
    local function at(...)
        local v = ffi.new("float[6]")
        for i, deg in ipairs({ ... }) do v[2 * i - 2], v[2 * i - 1] = math.cos(math.rad(deg)), math.sin(math.rad(deg)) end
        return v
    end
    c = QC.compare_vectors(at(0, 30, 70), at(0, 30, 70), 3, 2)
    check("the same vectors: cosine 1, nothing lost", c.ok and c.same and c.cosine > 0.9999999 and c.nearest == 0)
    c = QC.compare_vectors(at(0, 30, 70), at(0, 31, 70), 3, 2)
    check("1° off: cosine 0.99985, the same nearest texts: held", c.ok and not c.same and c.nearest == 0
        and math.abs(c.cosine - math.cos(math.rad(1))) < 1e-6, c.cosine)
    c = QC.compare_vectors(at(0, 34, 70), at(0, 36, 70), 3, 2)
    check("the middle text's nearest one another: what it loses, cos 34° − cos 36°, refused", not c.ok
        and math.abs(c.nearest - (math.cos(math.rad(34)) - math.cos(math.rad(36)))) < 1e-6 and c.cosine >= QC.COSINE, c.nearest)
    check("4° off: refused by the cosine alone", not QC.compare_vectors(at(0, 10, 70), at(0, 14, 70), 3, 2).ok)
    for i = 0, 2 do
        local v, z = at(0, 30, 70), at(0, 30, 70)
        v[2 * i] = 0 / 0; z[2 * i], z[2 * i + 1] = 0, 0
        c = QC.compare_vectors(at(0, 30, 70), v, 3, 2)
        check(("a NaN in vector %d: refused, and said; one of zeros: refused"):format(i), not c.ok and not c.finite
            and not QC.compare_vectors(at(0, 30, 70), z, 3, 2).ok)
    end
    -- the verdict: within the limits, and by the same bits where the library has no fast path
    check("the verdict", QC.passes({ ok = true, same = true }, true) and QC.passes({ ok = true, same = false }, false)
        and not QC.passes({ ok = true, same = false }, true) and not QC.passes({ ok = false, same = true }, true)
        and not QC.passes({ ok = false, same = false }, false))
    if not NAT.built then io.write("[SKIP] quality_check's run: no C compiler, nnkern not built\n"); return end
    local function run(args) return H.sh(("%s eval/nn/quality_check.lua %s 2>&1"):format(q(LUA), args)) end
    local models = ("--llama fx=%s --llama quants=%s --bert fx=%s"):format(q(files.llama), q(files.quants), q(files.bert))
    local out, code = run(("%s --inputs %s --lib %s --steps 20 --threads 2"):format(models, q(inputs), q(NAT.path)))
    local n_ok, n_same = select(2, out:gsub("\nok  ", "")), select(2, out:gsub("the same bits\n", ""))
    -- (on the fast path: other bits somewhere, not in every run — a step's attention and K-quant weights are exact)
    check("the fixture models: a prompt and steps of each Llama and the texts within the limits, " .. (NAT.fast
        and "by other bits" or "the same bits"), code == 0 and n_ok == 5 and (n_same == 5) == not NAT.fast, out)
    -- the same run with limits nothing can meet, in a process of its own: every line FAIL, exit 4
    H.write_file(base .. "/strict.lua", 'package.path = "./?.lua;./?/init.lua;" .. package.path\n'
        .. 'local QC = require("eval.nn.quality_check")\nQC.TOP, QC.COSINE = 2, 2\nos.exit(QC.main(arg))\n')
    out, code = H.sh(("%s %s %s --inputs %s --lib %s --steps 20 2>&1"):format(q(LUA), q(base .. "/strict.lua"), models,
        q(inputs), q(NAT.path)))
    check("past a limit: exit 4, every run named FAIL", code == 4 and select(2, out:gsub("\nFAIL ", "")) == 5
        and not out:find("\nok  ", 1, true), out)
    out, code = run("--llama fx=" .. q(files.llama) .. " --inputs " .. q(base) .. " --lib " .. q(NAT.path))
    check("inputs that are not there: exit 1, named", code == 1 and out:find("cannot read", 1, true), out)
    for _, bad in ipairs({ "", "--llama x", "--bogus 1", "--llama a=b --steps 1", "--llama a=b --threads" }) do
        out, code = run(bad)
        check(("usage: %q refused"):format(bad), code == 2 and out:find("usage:", 1, true), out)
    end
end)

os.execute("rm -rf " .. q(base))
T.finish()
