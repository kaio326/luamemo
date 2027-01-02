-- eval/tests/test_gguf_controls.lua
-- The in-process models' runtime controls (plan Phase 3.2): llama.cpp's log kept quiet (only errors), the threads a
-- model computes with (MEMO_GGUF_THREADS in the foreground, MEMO_MAINTAIN_THREADS in the background memo maintain),
-- a deadline that stops a generation in progress (memo maintain --max-seconds: a summary cut short is never stored),
-- and the background run's lower priority (nice 10). The stand-in shim (eval/fixtures/stub_gguf_shim.c) records the
-- controls it was given, and answers a prompt holding "@@SLOW" only after 3 seconds.
-- Run: luajit eval/tests/run.lua --only gguf_controls

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local ffi = require("luamemo.native.loader").ffi
local socket = require("socket")
local T = H.new("gguf controls")
local check, section, finish = T.check, T.section, T.finish

pcall(ffi.cdef, "int lmstub_state(int what);")
-- (the runner keeps MEMO_GGUF_* / MEMO_GEN_* knobs from the shell: the checks set these themselves)
for _, v in ipairs({ "MEMO_GGUF_THREADS", "MEMO_MAINTAIN_THREADS" }) do H.unsetenv(v) end
H.clear_model_settings()

local base = H.project("gguf_controls")
local CHATML = "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
local model = base .. "/chatml.model"
H.write_file(model, CHATML)

section("the background run: its own session, at niceness 10", function()
    local maintenance = require("luamemo.maintenance")
    local cmd = maintenance.spawn_command("repo:x", { summarize = true })
    -- (asked of the shell, not through os.execute's result: Debian's luajit returns true, not 0, and a test of `== 0`
    -- once hid that maintenance found neither nice nor setsid under that interpreter)
    local have_nice = select(2, H.sh("command -v nice")) == 0
    local have_setsid = select(2, H.sh("command -v setsid")) == 0
    -- (the shell that starts it asks whether setsid and nice are there: the real spawn below shows what it ran under)
    check("the command runs memo maintain under nice -n " .. maintenance.NICE .. ", in a session of its own (setsid), where they exist",
        cmd:find("command -v nice >/dev/null 2>&1 && n='nice -n 10';", 1, true) ~= nil
        and cmd:find("command -v setsid >/dev/null 2>&1 && s=setsid;", 1, true) ~= nil
        and cmd:find("$s $n 'memo' maintain --scope 'repo:x'", 1, true) ~= nil, cmd)
    if not have_nice then return end
    -- the real spawn: a stand-in for memo writes the niceness it runs at — and, where setsid exists (Linux), its session:
    -- `ps -o ni=` is POSIX, `sid` is not a keyword macOS's ps knows — on a line each (and a direct run's, for a baseline)
    local probe = "ps -o ni= -p $$" .. (have_setsid and "; ps -o sid= -p $$" or "")
    local out, bin = base .. "/nice.txt", base .. "/fake_memo.sh"
    H.write_file(bin, ("#!/bin/sh\n{ %s; } > %q\n"):format(probe, out))
    os.execute(("chmod +x %q"):format(bin))
    local function read(text) local ni, sid = tostring(text or ""):match("^%s*(%-?%d+)%s*(%d*)"); return tonumber(ni), sid end
    local direct, direct_sid = read(H.sh("sh -c '" .. probe .. "'"))
    H.setenv("MEMO__BIN", bin)
    H.unsetenv("MEMO_NO_MAINTENANCE")   -- (the runner's: no real process; this check starts one)
    local started = maintenance.spawn("repo:x", { summarize = true })
    H.setenv("MEMO_NO_MAINTENANCE", "1")
    H.unsetenv("MEMO__BIN")
    local got, sid
    for _ = 1, 100 do
        got, sid = read(H.slurp(out))
        if got and (sid ~= "" or not have_setsid) then break end
        socket.sleep(0.05)
    end
    check("a spawned memo maintain runs 10 nicer than the writer (" .. tostring(direct) .. " → " .. tostring(got) .. ")",
        started and direct and got and got == math.min(19, direct + 10))
    check("… and outside the writer's session (" .. tostring(direct_sid) .. " → " .. tostring(sid) .. ")",
        not have_setsid or (sid and sid ~= "" and direct_sid ~= "" and sid ~= direct_sid))
end, function() H.setenv("MEMO_NO_MAINTENANCE", "1"); H.unsetenv("MEMO__BIN") end)

-- ---------------------------------------------------------------------------------------------

local shims = {}
for name, flags in pairs({ full = "", old = "-DSTUB_054" }) do shims[name] = H.stub_shim(base .. "/" .. name .. ".so", flags) end
if not (shims.full and shims.old) then
    check("stand-in shims built (needs cc)", false, "cc missing or the build failed — the checks below were skipped")
    finish()
end

-- A copy of the stand-in under its own name is a library of its own (its own recorded state), and a fresh set of
-- the modules that hold a loaded shim and model (one of each per process, as in luamemo).
local own_shim = H.own_stub
local fresh = H.fresh_gguf
local function timed(fn, ...)
    local t0 = socket.gettime()
    local r = { fn(...) }
    return socket.gettime() - t0, unpack(r, 1, 3)
end

section("llama.cpp's log is quiet once the shim is loaded", function()
    fresh()
    local p = own_shim(shims.full)
    local lib = require("luamemo.embedders.native.ffi_shim").load({ gguf_shim_path = p })
    check("lmrt_quiet(1) at load", lib.lmstub_state(0) == 1, lib.lmstub_state(0))
    fresh()
    local ok = pcall(require("luamemo.embedders.native.ffi_shim").load, { gguf_shim_path = own_shim(shims.old) })
    check("a shim without lmrt_quiet still loads", ok)
end)

section("threads: MEMO_GGUF_THREADS, for the language model and the embedder", function()
    local ffishim = require("luamemo.embedders.native.ffi_shim")
    check("unset: llama.cpp's choice (nil)", ffishim.threads({}) == nil)
    check("the setting", ffishim.threads({ gguf_threads = 3 }) == 3)
    H.setenv("MEMO_GGUF_THREADS", "4")
    local from_env = ffishim.threads({})
    H.unsetenv("MEMO_GGUF_THREADS")
    check("the environment", from_env == 4, from_env)

    local gen = fresh()
    local p = own_shim(shims.full)
    assert(gen.load({ gguf_shim_path = p, gen_model = model, gguf_threads = 3 }))
    local lib = require("luamemo.embedders.native.ffi_shim").load({ gguf_shim_path = p })
    check("the language model computes with 3", lib.lmstub_state(2) == 3, lib.lmstub_state(2))

    gen = fresh()
    p = own_shim(shims.full)
    assert(gen.load({ gguf_shim_path = p, gen_model = model }))
    lib = require("luamemo.embedders.native.ffi_shim").load({ gguf_shim_path = p })
    check("unset: the model's threads are not touched", lib.lmstub_state(2) == 0, lib.lmstub_state(2))
    check("… and its context is the setting's default", lib.lmstub_state(5) == 4096, lib.lmstub_state(5))
    gen = fresh()
    p = own_shim(shims.full)
    assert(gen.load({ gguf_shim_path = p, gen_model = model, gen_n_ctx = 2048 }))
    check("MEMO_GEN_NCTX: the context it is loaded with", H.stub_state(p, 5) == 2048, H.stub_state(p, 5))

    fresh()
    p = own_shim(shims.full)
    local vec = require("luamemo.embedders.gguf_ffi").embed("hello", { gguf_shim_path = p, embedder_model = model, gguf_threads = 5 })
    lib = require("luamemo.embedders.native.ffi_shim").load({ gguf_shim_path = p })
    check("the embedder computes with 5", vec and lib.lmstub_state(1) == 5, lib.lmstub_state(1))

    gen = fresh()
    check("a shim without the setters: the model loads, nothing set",
        gen.load({ gguf_shim_path = own_shim(shims.old), gen_model = model, gguf_threads = 3 }) == true)
end)

section("a deadline stops a generation in progress, and a fragment is never an answer", function()
    local gen, llm = fresh()
    local cfg = { gguf_shim_path = own_shim(shims.full), gen_model = model }
    local dt, out, err, stopped = timed(gen.complete, "notes @@SLOW", cfg, { deadline = os.time() + 2 })
    check(("stopped at the deadline (%.1f s of a 3 s answer)"):format(dt), out == nil and stopped == true and err == llm.STOPPED
        and dt > 0.9 and dt < 2.6, tostring(err))
    dt, out = timed(gen.complete, "notes @@SLOW", cfg)
    check(("no deadline: the whole answer (%.1f s)"):format(dt), out and out:find('"title": "Slow"', 1, true) and dt >= 2.9, out)
    dt, out = timed(gen.complete, "notes @@SLOW", cfg, { deadline = os.time() + 30 })
    check("a deadline that is not reached: the whole answer", out and out:find('"title": "Slow"', 1, true), out)

    dt, out, err, stopped = timed(llm.chat, "notes @@SLOW", cfg, { deadline = os.time() + 2 })
    check("llm.chat passes the deadline on", out == nil and stopped == true and dt < 2.6, tostring(err))
    local s, serr
    dt, s, serr = timed(require("luamemo.summarizers.gguf").summarize, { { title = "a", body = "notes @@SLOW" } }, cfg,
        { deadline = os.time() + 2 })
    check("the in-process summarizer: cut short is an error, never a summary", s == nil and dt < 2.6
        and tostring(serr):find("time limit", 1, true) ~= nil, tostring(serr))

    -- a time box already over: nothing starts, not even the model's load
    local llm2
    gen, llm2 = fresh()
    local p0 = own_shim(shims.full)
    local c0 = { gguf_shim_path = p0, gen_model = model }
    local o1, e1, s1 = gen.complete("notes", c0, { deadline = os.time() - 1 })
    local o2, _, s2 = llm2.chat("notes", c0, { deadline = os.time() - 1 })
    local loads = H.stub_state(p0, 3)
    check("a deadline already passed: complete and llm.chat stop at once, with no model load",
        o1 == nil and e1 == llm2.STOPPED and s1 == true and o2 == nil and s2 == true and loads == 0, ("loads %d"):format(loads))
    -- (with a runtime that reads a template only from a loaded model, llm.chat's own check is what keeps it unloaded)
    local llm3
    gen, llm3 = fresh()
    local pold = own_shim(shims.old)
    local o3, _, s3 = llm3.chat("notes", { gguf_shim_path = pold, gen_model = model }, { deadline = os.time() - 1 })
    local loads_old = H.stub_state(pold, 3)
    check("… also with the 0.5.4 runtime, where reading the format would load the model",
        o3 == nil and s3 == true and loads_old == 0, ("loads %d"):format(loads_old))

    gen = fresh()
    local old = { gguf_shim_path = own_shim(shims.old), gen_model = model }
    dt, out = timed(gen.complete, "notes @@SLOW", old, { deadline = os.time() + 2 })
    check(("a shim without lmgen_complete2 runs to the end, as before (%.1f s)"):format(dt),
        out and out:find('"title": "Slow"', 1, true) and dt >= 2.9, out)
end)

section("a prompt is counted before it is computed: llama.cpp ends the process at one longer than the context", function()
    local gguf = require("luamemo.summarizers.gguf")
    H.setenv("STUB_TOKEN_BYTES", "1")   -- (as notes in Chinese or full of symbols: far more tokens than luamemo estimates)
    local _, llm = fresh()
    local cfg = { gguf_shim_path = own_shim(shims.full), gen_model = model, gen_n_ctx = 300 }
    local n = #llm.prompt("hi", cfg)
    check("the room left is the context less the prompt's tokens", llm.room("hi", cfg) == 300 - n, llm.room("hi", cfg))
    local fits = ("x"):rep(300 - n + 2)
    check("one that just fits is answered", llm.room(fits, cfg) == 0 and llm.chat(fits, cfg) == (llm.prompt(fits, cfg)))
    local out, err = llm.chat(fits .. "x", cfg)
    check("a token more: refused, with both numbers and the setting to raise", out == nil
        and err == "generate: the prompt is 301 tokens and the context holds 300 (MEMO_GEN_NCTX)", err)
    local notes = {}
    for i = 1, 8 do notes[i] = { title = "note " .. i, body = ("0x7f;{[9]}="):rep(200) } end
    _, llm = fresh()
    gguf = require("luamemo.summarizers.gguf")
    cfg = { gguf_shim_path = own_shim(shims.full), gen_model = model, gen_n_ctx = 6000 }
    local prompt = gguf.request(notes, cfg)
    local room = llm.room(prompt, cfg)
    check("a summary's notes are clipped until the answer has its 600 tokens, and no further", room >= 600 and room < 2000
        and prompt:find("note 8", 1, true) ~= nil, room)
    _, llm = fresh()
    gguf = require("luamemo.summarizers.gguf")
    local old = { gguf_shim_path = own_shim(shims.old), gen_model = model, gen_n_ctx = 6000 }
    check("a runtime that can't count: no answer about the room, the estimate stays, and it runs as before",
        llm.room("hi", old) == nil and #gguf.request(notes, old) > #prompt and llm.chat("hi", old) == (llm.prompt("hi", old)))
end, function() H.unsetenv("STUB_TOKEN_BYTES") end)

section("the time box reaches every model call of memo maintain", function()
    H.setup({ summarizer_adapter = "testcap" })
    local seen = {}
    package.loaded["luamemo.summarizers.testcap"] = { summarize = function(mems, _, opts)
        seen[#seen + 1] = opts and opts.deadline or false
        return { title = "T", body = "A summary of " .. #mems .. " notes." }
    end }
    local store, summarizer = require("luamemo.store"), require("luamemo.summarizer")
    local scope = "repo:controls-deadline"
    for i = 1, 3 do assert(store.write({ scope = scope, title = "note " .. i, body = "a plain note number " .. i, dedup_strategy = "append" })) end
    local res = summarizer.run({ scope = scope, max_batches = 1, retention_days = 0, weight_threshold = 1e9, deadline = 12345 })
    check("summarizer.run gives the adapter its deadline", res.summarised == 1 and seen[1] == 12345, tostring(seen[1]))

    local maintenance = require("luamemo.maintenance")
    local got
    H.with(maintenance, "local_model", function() return true end, H.with, summarizer, "run", function(o) got = o; return { summarised = 0 } end,
        maintenance.run, scope, { summarize = true }, { deadline = os.time() + 60 })
    check("maintenance.run gives the summarizer its time box", got and got.deadline and got.deadline >= os.time() + 50, got and got.deadline)

    local consolidate = require("luamemo.consolidate")
    local digest_opts
    local dscope = "repo:controls-digest"   -- (the digest works on raw session events: tier 0)
    for i = 1, 2 do
        assert(store.write({ scope = dscope, title = "", body = "a raw session event about the backup schedule " .. i,
            importance = 0.2, tier = 0, dedup_strategy = "append" }))
    end
    H.with(consolidate, "process", function(_, o) digest_opts = o; return { reinforced = 0, synthesised = 0, errors = {} } end,
        require("luamemo.digest").run, dscope, { deadline = 888 })
    check("the digest gives consolidate.process its deadline", digest_opts ~= nil and digest_opts.deadline == 888,
        digest_opts and ("deadline " .. tostring(digest_opts.deadline)) or "process not called")

    local with = {}
    for k, v in pairs(require("luamemo").config) do with[k] = v end
    with.summarizer_adapter = "testcap"
    consolidate.configure(with)
    seen = {}
    local cscope = "repo:controls-synth"
    for _ = 1, 2 do assert(store.write({ scope = cscope, title = "", body = "a plain note about the loading dock opening hours", dedup_strategy = "append" })) end
    consolidate.process(cscope, { deadline = 777 })
    consolidate.configure(require("luamemo").config)
    check("an observation's wording gets the deadline (consolidate → the adapter)", seen[1] == 777, tostring(seen[1]))
end)

section("a text longer than the in-process embedder reads is stored flagged was_truncated (plan 3.7)", function()
    fresh()
    for _, m in ipairs({ "luamemo.embed", "luamemo.store" }) do package.loaded[m] = nil end
    H.setup({ embedder_local = "gguf_ffi", embedder_model = model, gguf_shim_path = own_shim(shims.full), embed_dim = 384 })
    local store = require("luamemo").store
    local long = ("the backup runs nightly and keeps fourteen copies "):rep(100)   -- 5,100 bytes: past the stand-in's 4,000
    local r1 = assert(store.write({ scope = "repo:trunc", title = "long", body = long, dedup_strategy = "append" }))
    local r2 = assert(store.write({ scope = "repo:trunc", title = "short", body = "a short note about the printer", dedup_strategy = "append" }))
    check("the long one: was_truncated, with a vector", r1.was_truncated == true
        and H.count("SELECT count(*) FROM lm_memories WHERE id = ? AND was_truncated = 1 AND embedding IS NOT NULL", r1.id) == 1,
        tostring(r1.was_truncated))
    check("the short one: not truncated", r2.was_truncated == false, tostring(r2.was_truncated))
    check("… and memo doctor's count sees it (corpus_health_check)",
        (require("luamemo").corpus_health_check() or {}).truncated == 1)
    -- memo embed (embed.inspect) names the model the embedder used — given as gguf_model alone, too (settings.gguf_model)
    local cfg = require("luamemo").config
    local saved = cfg.embedder_model
    cfg.embedder_model, cfg.gguf_model = nil, model
    local real_getenv = os.getenv   -- (no model from the environment: the runner may set MEMO_GGUF_MODEL)
    local embed = require("luamemo.embed")
    embed.configure(cfg)   -- (this section reloaded the module: the copy luamemo configured is another)
    local function no_model_env(k)
        if k == "MEMO_GGUF_MODEL" or k == "MEMO_GEMMA_MODEL" then return nil end
        return real_getenv(k)
    end
    local info, ierr = H.with(os, "getenv", no_model_env, embed.inspect, "hello there")
    cfg.embedder_model, cfg.gguf_model = saved, nil
    check("memo embed names the model the embedder used (given as gguf_model)", info and info.model == "chatml.model",
        info and tostring(info.model) or tostring(ierr))
end, function()
    for _, m in ipairs({ "luamemo.embed", "luamemo.store" }) do package.loaded[m] = nil end
    fresh()
end)

section("memo maintain --max-seconds stops a summary in progress, and writes nothing", function()
    local state = base .. "/state.txt"
    local p = H.summarized_project(base .. "/slow", ("MEMO_GGUF_SHIM=%q MEMO_GEN_MODEL=%q MEMO_SUMMARIZER_ADAPTER=gguf STUB_STATE_FILE=%q")
        :format(own_shim(shims.full), model, state))
    p.write("repo:slow", { "notes @@SLOW 1", "notes @@SLOW 2", "notes @@SLOW 3" })
    local function counts()
        local summaries, shown = p.rows("repo:slow")
        return #summaries, shown
    end
    -- (the answer takes 20 s here, the box 5: "cut" is a few seconds, "not cut" 20 and more — far apart on any runner.
    -- The box is counted in whole seconds, os.time() + 5, so it lasts 4 to 5 s, which memo's start has to fit in: when it
    -- is over before the model is reached, nothing loads at all. A box of 2 was, once, on a busy machine)
    local dt, out, code = timed(p.memo, "maintain --scope repo:slow --summarize --max-seconds 5",
        "MEMO_GGUF_THREADS=8 STUB_SLOW_SECONDS=20")
    local s, v = counts()
    check(("--max-seconds 5: back in seconds (%.1f s; the answer takes 20)"):format(dt), code == 0 and dt < 12, out)
    check("… no summary written, the three notes as they were", s == 0 and v == 3, ("summaries %d, notes %d"):format(s, v))
    local st = H.slurp(state) or ("the model was never reached; memo said: " .. out)
    check("… computing with MEMO_MAINTAIN_THREADS (2), not the foreground's MEMO_GGUF_THREADS (8)",
        st:find("gen_threads=2", 1, true) ~= nil and not st:find("gen_threads=8", 1, true), st)
    check("… with llama.cpp's log quiet", st:find("quiet=1", 1, true) ~= nil, st)

    os.remove(state)
    dt, out, code = timed(p.memo, "maintain --scope repo:slow --summarize --max-seconds 30", "MEMO_MAINTAIN_THREADS=3")
    s, v = counts()
    check(("positive control — a time box the answer fits in: the summary is written (%.1f s)"):format(dt),
        code == 0 and s == 1 and v == 0, out .. (" summaries %d, visible notes %d"):format(s, v))
    check("… with MEMO_MAINTAIN_THREADS=3", (H.slurp(state) or ""):find("gen_threads=3", 1, true) ~= nil, H.slurp(state))
end)

section("the code map's background refresh computes with MEMO_MAINTAIN_THREADS, one by hand with MEMO_GGUF_THREADS", function()
    local home, proj, state = base .. "/home-map", base .. "/proj-map", base .. "/state-map.txt"
    os.execute(("mkdir -p %q %q"):format(home, proj))
    local env = "env -u MEMO_GGUF_THREADS -u MEMO_MAINTAIN_THREADS " .. H.memo_env(home, proj)
        .. (" MEMO_DB=%q MEMO_EMBEDDER=gguf_ffi MEMO_GGUF_MODEL=%q MEMO_EMBED_DIM=384 MEMO_GGUF_SHIM=%q STUB_STATE_FILE=%q"
        .. " MEMO_NO_MAINTENANCE=1"):format(base .. "/map.db", model, own_shim(shims.full), state)
    local out, code = H.memo_in(env, proj, ("index ingest --scope codeindex:threads --root %q"):format(proj))
    check("(control) a map", code == 0, out)
    for i, case in ipairs({ { "--quiet", "", 2 }, { "--quiet", " MEMO_MAINTAIN_THREADS=3", 3 }, { "", "", 8 } }) do
        H.put(proj, "f" .. i .. ".lua", ("local M = {}\nfunction M.f%d() end\nreturn M\n"):format(i))
        os.remove(state)
        out, code = H.memo_in(env .. " MEMO_GGUF_THREADS=8" .. case[2], proj, "index refresh --scope codeindex:threads " .. case[1])
        local used = {}
        for n in (H.slurp(state) or ""):gmatch("embed_threads=(%d+)") do used[#used + 1] = n end
        check(("memo index refresh %s%s: %d threads"):format(case[1], case[2], case[3]),
            code == 0 and table.concat(used, " ") == tostring(case[3]), table.concat(used, " ") .. " " .. out)
    end
end)

finish()
