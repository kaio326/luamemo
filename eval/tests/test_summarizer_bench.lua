-- eval/tests/test_summarizer_bench.lua — eval/summarizer_bench.lua's guards that need no model and no database
-- (plan Phase 4.3): `--blind` puts several `--read` runs' summaries of the same batches into one reading file that
-- names no model and gives no reason a summary is missing, with the letters' key in a file of its own, both 0600;
-- runs over other batches, a file that is no `--read` file, a missing run and bad arguments are refused; the
-- in-process model's own flags are refused for another backend; and the plain prompt's JSON line is still the one
-- summarizers/_common writes.
--
-- Run: luajit eval/tests/run.lua --only summarizer_bench   (only through the runner)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("summarizer_bench")
H.clear_model_settings()
local check, section = T.check, T.section
local json = require("luamemo.json")
local util = require("luamemo.util")
local q = util.shell_quote

local LUA_BIN = H.lua_bin()
local base = H.tmp_path("summarizer_bench_" .. (os.time() % 100000))
local xdg = base .. "/xdg"
local dir = xdg .. "/luamemo/eval-data/summaries"
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(dir))))

-- The bench as a child, with its data directory in this test's own place (`env`: more VAR=value words before it)
-- → exit code, output.
local function bench(args, env)
    local out, code = H.sh(("%sXDG_DATA_HOME=%s %s eval/summarizer_bench.lua %s"):format(env and (env .. " ") or "", q(xdg),
        q(LUA_BIN), args))
    return code, out
end

-- A --read run's NAME.json, as the bench writes it: two batches of two notes, one summary each (or none).
local SOURCES = {
    { scope = "repo:a", sources = { { title = "port", body = "The staging port is 8081." }, { title = "db", body = "Postgres 16." } } },
    { scope = "repo:b", sources = { { title = "deploy", body = "Deploys run on Friday." }, { title = "freeze", body = "No deploy in December." } } },
}
local function run_file(name, model, summaries, sources)
    local batches = {}
    for i, b in ipairs(sources or SOURCES) do
        batches[i] = { scope = b.scope, sources = b.sources, summary = summaries[i], raw = "raw answer of " .. model,
                       err = summaries[i] == nil and ("error from " .. model) or nil }
    end
    H.write_file(dir .. "/" .. name .. ".json", json.encode({ model = model, prompt = "json", batches = batches }))
end

run_file("runA", "in-process ModelAlpha.gguf", { { title = "Alpha title one", body = "Alpha body one." },
                                                 { title = "Alpha title two", body = "Alpha body two." } })
run_file("runB", "Ollama modelbeta:e4b", { { title = "Beta title one", body = "Beta body one." }, nil })

section("--blind: one reading file, no model named, the key apart", function()
    local code, out = bench("--blind blindout runA runB")
    check("it succeeds", code == 0, out)
    local md = H.slurp(dir .. "/blindout.md") or ""
    local key = json.decode(H.slurp(dir .. "/blindout.key.json") or "{}")
    key = type(key) == "table" and key or nil
    check("both files are private (0600)", H.mode(dir .. "/blindout.md") == "600" and H.mode(dir .. "/blindout.key.json") == "600",
        tostring(H.mode(dir .. "/blindout.md")))
    for _, secret in ipairs({ "runA", "runB", "ModelAlpha", "modelbeta", "Ollama", "in-process", "raw answer", "error from" }) do
        check("the reading file does not say " .. secret, not md:find(secret, 1, true))
    end
    check("every batch's sources are there", md:find("The staging port is 8081.", 1, true) and md:find("No deploy in December.", 1, true))
    check("every summary is there, under a letter, with a line to mark it",
        md:find("Alpha body one.", 1, true) and md:find("Alpha body two.", 1, true) and md:find("Beta body one.", 1, true)
        and H.count_of(md, "### Summary ") == 4 and H.count_of(md, "Marks: ") == 4, md)
    check("a missing summary says only that, no reason (a reason could name its model)", H.count_of(md, "_(no summary)_") == 1)
    local mapped = key and key.batches and #key.batches == 2
    for i = 1, 2 do
        local b = mapped and key.batches[i]
        mapped = mapped and b.A and b.B and b.A ~= b.B and (b.A == "runA" or b.A == "runB") and (b.B == "runA" or b.B == "runB")
    end
    check("the key maps each batch's letters to the two runs", mapped, H.slurp(dir .. "/blindout.key.json"))
    check("the key names the models", key and key.runs and #key.runs == 2 and key.runs[1].model == "in-process ModelAlpha.gguf")
end)

section("--blind refuses what it cannot compare", function()
    local other = { SOURCES[1], { scope = "repo:b", sources = { { title = "deploy", body = "Deploys run on Monday." } } } }
    run_file("runC", "ModelGamma", { { title = "x", body = "y" }, { title = "x", body = "y" } }, other)
    local code, out = bench("--blind out2 runA runC")
    check("runs over other batches: refused (exit 1), naming both", code == 1 and out:find("runC was not run on the batches of runA", 1, true), out)
    check("… and no reading file is written", not util.exists(dir .. "/out2.md"))
    H.write_file(dir .. "/notaread.json", json.encode({ model = "x" }))
    code, out = bench("--blind out3 runA notaread")
    check("a file that is no --read file: refused (exit 1)", code == 1 and out:find("is not a --read file", 1, true), out)
    code, out = bench("--blind out4 runA nosuchrun")
    check("a missing run: refused (exit 1), saying how one is made", code == 1 and out:find("with one --backend", 1, true), out)
    code, out = bench("--blind out5 runA")
    check("one run is nothing to compare: a usage error (exit 2)", code == 2 and out:find("at least two NAMEs", 1, true), out)
    code, out = bench("--blind ../escape runA runB")
    check("a name that is a path: a usage error (exit 2), nothing written outside", code == 2
        and not util.exists(xdg .. "/luamemo/eval-data/escape.md"), out)
end)

section("arguments", function()
    for _, a in ipairs({ "--prompt plain", "--full", "--threads 2", "--backend ollama --full", "--backend both --prompt plain" }) do
        local code, out = bench(a .. " --db nothing.db")
        check("the in-process model's own flag without --backend gguf is refused (" .. a .. ")",
            code == 2 and out:find("add --backend gguf", 1, true), out)
    end
    H.write_file(dir .. "/keepme.json", json.encode({ model = "an earlier run", batches = {} }))
    local bcode, bout = bench("--backend Gguf --read keepme --db nothing.db")
    check("an unknown --backend is a usage error before anything runs — an earlier NAME.json is kept",
        bcode == 2 and bout:find("--backend takes both, gguf or ollama", 1, true) and util.exists(dir .. "/keepme.json"), bout)
    for _, a in ipairs({ "--threads 0", "--threads 1.5", "--prompt yaml" }) do
        local code, out = bench("--backend gguf " .. a .. " --db nothing.db")
        check("a bad value is a usage error (" .. a .. ")", code == 2, out)
    end
end)

section("--score: saved runs measured again, other spellings apart from inventions", function()
    local sources = { { scope = "repo:a", sources = { { title = "release 0.3.0", body = "Phases 16 and 17 ended on 2026-11-02; see copilot-instructions.md." } } } }
    -- (11 tokens: 2 as they are; v0.3.0, 2026, 16-17 other spellings; copilot_instructions.md and 8081 in no source)
    run_file("spelled", "m", { { title = "0.3.0", body = "On 2026-11-02 v0.3.0, 2026, 16-17." } }, sources)
    run_file("invents", "m", { { title = "0.3.0", body = "Port 8081, copilot_instructions.md, 17/18." } }, sources)
    local code, out = bench("--score spelled invents")
    local a, b = out:match("(spelled[^\n]*)\n(invents[^\n]*)")
    check("other spellings of what the sources hold are not inventions", code == 0 and a and a:find("invented  0.0 %%, respelled 60.0 %%"), out)
    check("a name with a letter changed, a number and a range with one that is nowhere are", b and b:find("invented 75.0 %%, respelled  0.0 %%"), out)
    -- (a batch the model gave no summary of, as --read saves it: left out of the means, and said)
    run_file("half", "m", { { title = "port", body = "The staging port is 8081." } })
    run_file("nothing", "m", {})
    code, out = bench("--score half nothing")
    a, b = out:match("(half[^\n]*)\n(nothing[^\n]*)")
    check("a batch without a summary is counted, not scored", code == 0 and a and a:find("1 of 2 batches with a summary", 1, true)
        and a:find("keeps 100.0 %% of the facts") and a:find("invented  0.0 %%"), out)
    check("a run without any: no numbers", b and b:find("0 of 2 batches with a summary · no summary to measure", 1, true) and not b:find("keeps", 1, true), out)
    code, out = bench("--score nosuchrun")
    check("a run that is not there: named, exit 1", code == 1 and out:find("nosuchrun", 1, true), out)
    check("no name, or one that is a path: how it is used, exit 2", (bench("--score")) == 2 and (bench("--score ../x")) == 2)
end)

section("the plain prompt's JSON line is the one summarizers/_common writes", function()
    -- (--prompt plain replaces exactly this line; were it reworded there, the bench would stop at its next plain run)
    local text = require("luamemo.summarizers._common").summary_prompt({ { title = "t", body = "b" } })
    check("summary_prompt holds the line --prompt plain replaces",
        text:find('Output JSON: { "title": "...", "body": "..." }.\n', 1, true) ~= nil, text)
    local bench_src = H.slurp("eval/summarizer_bench.lua") or ""
    check("… and the bench names that same line", bench_src:find([[local JSON_LINE = 'Output JSON: { "title": "...", "body": "..." }.\n']], 1, true) ~= nil)
end)

-- A real run, with no real model: four notes in a bench database, the stand-in runtime as the in-process model (it
-- answers with the prompt it got) and an Ollama URL that names no server.
local have_cc = (H.sh("command -v cc")) ~= ""
section("--read: NAME.json for one backend; with two, none, and an older one removed", function()
    local shim = have_cc and H.stub_shim(base .. "/stub.so", "")
    if not shim then check("stand-in runtime built (needs cc)", false, "cc missing or the build failed"); return end
    local model = base .. "/chatml.model"
    H.write_file(model, "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' }}")
    local db = base .. "/bench-tiny.db"
    H.bench_db(db, { "body of note 1 with words 1", "body of note 2 with words 2", "body of note 3 with words 3", "body of note 4 with words 4" })
    -- (an Ollama URL with no host fails before any connection: a closed local port is refused at once on most
    -- machines, but on some — WSL — the connection hangs until the 15-minute timeout)
    local run = ("--db %s --batches 2 --size 2 --gguf-model %s --ollama-url http:///api/generate"):format(q(db), q(model))
    local env = "MEMO_GGUF_SHIM=" .. q(shim)
    local code, out = bench(run .. " --backend gguf --read oneback", env)
    local text = H.slurp(dir .. "/oneback.json")
    local side = text and json.decode(text)
    side = type(side) == "table" and side or nil
    check("one backend: NAME.md and NAME.json, 0600", code == 0 and util.exists(dir .. "/oneback.md") and side ~= nil
        and H.mode(dir .. "/oneback.json") == "600", out)
    check("… NAME.json has each batch's sources and the model's whole answer",
        side and #side.batches == 2 and #side.batches[1].sources == 2 and type(side.batches[1].raw) == "string"
        and side.batches[1].raw:find("body of note", 1, true) ~= nil)
    -- (the stand-in answers with its prompt: no JSON in it, so each summary is missing, with the reason)
    local md1 = H.slurp(dir .. "/oneback.md") or ""
    check("… NAME.md: every batch's sources, a heading naming the model, why a summary is missing, a line to mark",
        md1:find("body of note 1", 1, true) and md1:find("body of note 4", 1, true)
        and H.count_of(md1, "### Summary — in-process chatml.model") == 2
        and H.count_of(md1, "_(no summary: the answer held none)_") == 2 and H.count_of(md1, "Marks: ") == 2, md1)
    H.write_file(dir .. "/twoback.json", json.encode({ model = "an older run", batches = {} }))
    code, out = bench(run .. " --backend both --read twoback", env)
    local md2 = H.slurp(dir .. "/twoback.md") or ""
    check("two backends: NAME.md with both, each named, Ollama's missing summaries saying why", code == 0
        and H.count_of(md2, "### Summary — in-process chatml.model") == 2 and H.count_of(md2, "### Summary — Ollama ") == 2
        and H.count_of(md2, "invalid host") == 2, out)
    check("… no NAME.json, and the older one is gone (--blind would take it for this run's)",
        not util.exists(dir .. "/twoback.json") and out:find("no twoback.json for --blind", 1, true), out)
    -- The in-process model's own flags work with --backend gguf (they are refused only for another backend); the
    -- stand-in records the thread count it is given ($STUB_STATE_FILE).
    local state = base .. "/stub_state"
    code, out = bench(("--db %s --batches 1 --size 2 --gguf-model %s --backend gguf --threads 2 --full --prompt plain")
        :format(q(db), q(model)), env .. " STUB_STATE_FILE=" .. q(state))
    check("--backend gguf --threads 2 --full --prompt plain runs, and its plain answer counts as parsed",
        code == 0 and out:find("parsed 100 %", 1, true) ~= nil, out)
    check("… and the model computes with the 2 threads asked for", (H.slurp(state) or ""):find("gen_threads=2", 1, true) ~= nil,
        H.slurp(state))
end)

os.execute("rm -rf " .. q(base))
T.finish()
