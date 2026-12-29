-- eval/tests/test_recall_bench.lua — `recall_bench.lua --mode ci` holds its locked baseline (hash embedder, the
-- synthetic corpus eval/helpers.lua generates), so a ranking change that moves recall@K or MRR fails the suite, not
-- only a manual audit. The corpus and the result are written in this test's own temp directory (never eval/data or
-- eval/results), into the database the runner gives this file.
--
-- Run: luajit eval/tests/run.lua --only recall_bench   (only through the runner)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("recall bench")
local check, section = T.check, T.section
local util = require("luamemo.util")
local q = util.shell_quote

section("--mode ci: the generated corpus meets the locked baseline", function()
    local dir = H.tmp_path("recall_bench_" .. util.random_hex(6))
    os.execute("mkdir -p " .. q(dir))
    local corpus, out = dir .. "/corpus.json", dir .. "/out/recall.json"
    local text, code = H.sh(("MEMO_NO_MAINTENANCE=1 %s eval/recall_bench.lua --mode ci --corpus %s --out %s")
        :format(q(H.lua_bin()), q(corpus), q(out)))
    check("exit 0 and 'OK: all metrics within tolerance'", code == 0 and text:find("OK: all metrics within tolerance", 1, true) ~= nil, text)
    check("the corpus was generated where --corpus said", util.exists_path(corpus))
    local ok, report = pcall(require("luamemo.json").decode, util.read_file(out) or "")
    check("the result names the hash embedder and 33 questions",
        ok and type(report) == "table" and report.embedder == "hash" and report.n_questions == 33, out)
    os.execute("rm -rf " .. q(dir))
end)

section("LongMemEval: no stored title tells which session is the right one", function()
    local json, sqlite = require("luamemo.json"), require("luamemo.native.sqlite")
    local dir = H.tmp_path("recall_bench_" .. util.random_hex(6))
    os.execute("mkdir -p " .. q(dir))
    local function turns(text) return { { role = "user", content = text } } end
    H.write_file(dir .. "/lme.json", json.encode({ { question_id = "q1", question_type = "t", question = "Which bird did I see?",
        haystack_session_ids = { "answer_1", "ultrachat_2" }, haystack_sessions = { turns("I saw a kestrel."), turns("Soup is warm.") },
        haystack_dates = { "2023/01/15 (Sun) 14:22", "2023/01/16 (Mon) 14:22" }, answer_session_ids = { "answer_1" } } }))
    for name, cmd in pairs({ ["longmemeval_run"] = "eval/longmemeval_run.lua --embedder hash --corpus %s --out %s",
            ["recall_bench"] = "eval/recall_bench.lua --mode ci --corpus %s --out %s" }) do
        local file = name .. ".db"
        local corpus = name == "longmemeval_run" and "/lme.json" or "/gen.json"
        local text, code = H.sh(("MEMO_DB=%s MEMO_NO_MAINTENANCE=1 %s " .. cmd)
            :format(q(dir .. "/" .. file), q(H.lua_bin()), q(dir .. corpus), q(dir .. "/" .. name .. ".json")))
        local bench = assert(sqlite.open(dir .. "/" .. file, { readonly = true }))
        local rows = bench:first("SELECT count(*) AS n, count(DISTINCT title) AS titles, "
            .. "count(json_extract(metadata, '$.session_id')) AS ids FROM lm_memories WHERE kind = 'session'")
        bench:close()
        check(name .. ": every session has the same title, and its id in the metadata", code == 0 and rows.n >= 2 and rows.titles == 1
            and rows.ids == rows.n, code == 0 and json.encode(rows) or text)
    end
    os.execute("rm -rf " .. q(dir))
end)

section("--mode ci: a drift fails it", function()
    -- the same run with a corpus missing one question cannot meet the baseline (n_questions and the metrics move)
    local dir = H.tmp_path("recall_bench_" .. util.random_hex(6))
    os.execute("mkdir -p " .. q(dir))
    local full = dir .. "/full.json"
    local gen_text, gen_code = H.sh(("%s eval/helpers.lua %s"):format(q(H.lua_bin()), q(full)))
    check("eval/helpers.lua generates the corpus", gen_code == 0 and util.exists_path(full), gen_text)
    local json = require("luamemo.json")
    local rows = json.decode(util.read_file(full) or "") or {}
    table.remove(rows)
    local short = dir .. "/short.json"
    H.write_file(short, json.encode(rows))
    local text, code = H.sh(("MEMO_NO_MAINTENANCE=1 %s eval/recall_bench.lua --mode ci --corpus %s --out %s")
        :format(q(H.lua_bin()), q(short), q(dir .. "/r.json")))
    check("exit 1 with 'FAIL: baseline drift detected' naming n_questions",
        code == 1 and text:find("FAIL: baseline drift detected", 1, true) ~= nil and text:find("n_questions", 1, true) ~= nil, text)
    -- the drift this guard exists for: the same 33 questions, ranked differently (one question's answer is no
    -- longer in its haystack, so it misses) — the metrics alone must fail it
    rows = json.decode(util.read_file(full) or "") or {}
    rows[1].answer_session_ids = { "no-such-session" }
    local moved = dir .. "/moved.json"
    H.write_file(moved, json.encode(rows))
    local mtext, mcode = H.sh(("MEMO_NO_MAINTENANCE=1 %s eval/recall_bench.lua --mode ci --corpus %s --out %s")
        :format(q(H.lua_bin()), q(moved), q(dir .. "/m.json")))
    check("33 questions, one ranked differently: exit 1 naming mrr and recall@20, not n_questions",
        mcode == 1 and mtext:find("FAIL: baseline drift detected", 1, true) ~= nil and mtext:find("%s+mrr%s+got") ~= nil
        and mtext:find("%s+recall@20%s+got") ~= nil and mtext:find("n_questions   got", 1, true) == nil, mtext)
    os.execute("rm -rf " .. q(dir))
end)

section("--corpus with a space in its path: generated there, nowhere else", function()
    local dir = H.tmp_path("recall_bench_" .. util.random_hex(6))
    os.execute("mkdir -p " .. q(dir .. "/a b"))
    local text, code = H.sh(("MEMO_NO_MAINTENANCE=1 %s eval/recall_bench.lua --mode ci --corpus %s --out %s")
        :format(q(H.lua_bin()), q(dir .. "/a b/c.json"), q(dir .. "/r.json")))
    check("exit 0, the corpus is at the path given, and no file named after the part before the space",
        code == 0 and util.exists_path(dir .. "/a b/c.json") and not util.exists_path(dir .. "/a"), text)
    -- the interpreter's own path is quoted too: the corpus is generated by the same interpreter, here one whose
    -- directory has a space in its name (a link to the real one)
    local real_lua = H.sh("command -v " .. q(H.lua_bin()))
    os.execute(("mkdir -p %s && ln -s %s %s"):format(q(dir .. "/l j"), q(real_lua), q(dir .. "/l j/luajit")))
    local itext, icode = H.sh(("MEMO_NO_MAINTENANCE=1 %s eval/recall_bench.lua --mode ci --corpus %s --out %s")
        :format(q(dir .. "/l j/luajit"), q(dir .. "/a b/c2.json"), q(dir .. "/r2.json")))
    check("an interpreter in a directory with a space: exit 0 and the corpus is generated",
        icode == 0 and util.exists_path(dir .. "/a b/c2.json") and not util.exists_path(dir .. "/l"), itext)
    os.execute("rm -rf " .. q(dir))
end)

T.finish()
