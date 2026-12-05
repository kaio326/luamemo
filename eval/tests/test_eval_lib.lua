-- eval/tests/test_eval_lib.lua — the helpers every eval runner shares (eval/lib.lua): the seeded generator gives the
-- same numbers as the copies it replaced (results that depend on a seed must not move), the shuffle is a
-- deterministic permutation, JSON Lines errors name the bad line, the median is the median, and text for a terminal
-- loses its escape sequences.
--
-- Run: luajit eval/tests/run.lua --only eval_lib   (only through the runner)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("eval lib")
local check, section = T.check, T.section
local lib = require("eval.lib")

section("the seeded generator: the same sequence as the runners' own copies had", function()
    -- the copy corpus_run.lua and corpus/sources.lua carried (state 0 becomes 1)
    local function old_lcg(seed)
        local state = (tonumber(seed) or 1) % 2147483647
        if state == 0 then state = 1 end
        return function(n) state = (state * 48271) % 2147483647; return (state % n) + 1 end
    end
    local same = true
    for _, seed in ipairs({ 1, 7, 42, 0, 2147483647, 123456789, -5, "17" }) do
        local a, b = lib.rng(seed), old_lcg(seed)
        for _ = 1, 50 do if a(97) ~= b(97) then same = false end end
    end
    check("rng matches the old copy for every seed tried (0, the modulus, negative and text included)", same)
    -- the float copy corpus/simulate.lua carried
    local function old_float(seed)
        local state = (tonumber(seed) or 1) % 2147483647
        if state == 0 then state = 1 end
        return function() state = (state * 48271) % 2147483647; return state / 2147483647 end
    end
    local fa, fb, fsame = lib.uniform(99), old_float(99), true
    for _ = 1, 50 do local x, y = fa(), fb(); if x ~= y or x <= 0 or x >= 1 then fsame = false end end
    check("uniform matches the old float copy and stays in (0, 1)", fsame)
    local r1, r2, differ = lib.rng(1), lib.rng(2), false
    for _ = 1, 20 do if r1(1000) ~= r2(1000) then differ = true end end
    check("another seed gives other numbers", differ)
end)

section("shuffle", function()
    local list = {}
    for i = 1, 30 do list[i] = i end
    local a, b = lib.shuffle(list, lib.rng(5)), lib.shuffle(list, lib.rng(5))
    check("deterministic for one seed", table.concat(a, ",") == table.concat(b, ","))
    check("a permutation that changed the order", #a == 30 and table.concat(a, ",") ~= table.concat(list, ","))
    local seen, all = {}, true
    for _, v in ipairs(a) do seen[v] = true end
    for i = 1, 30 do if not seen[i] then all = false end end
    check("…holding every element once", all)
    check("the input is left as it was", list[1] == 1 and list[30] == 30)
    -- the in-place copy corpus/sources.lua carried
    local old = { unpack(list) }
    local state = 11 % 2147483647
    for i = #old, 2, -1 do
        state = (state * 48271) % 2147483647
        local j = (state % i) + 1
        old[i], old[j] = old[j], old[i]
    end
    check("the same order as the old in-place shuffle for the same seed", table.concat(lib.shuffle(list, lib.rng(11)), ",") == table.concat(old, ","))
end)

section("JSON Lines", function()
    local path = H.tmp_path("lib_jsonl_" .. os.time())
    H.write_file(path, '{"a":1}\n\n  \n{"b":"x"}\n')
    local rows = lib.read_jsonl(path)
    check("blank lines are skipped, objects read in order", #rows == 2 and rows[1].a == 1 and rows[2].b == "x")
    H.write_file(path, '{"a":1}\nnot json\n')
    local ok, err = pcall(lib.read_jsonl, path)
    check("a corrupt line is an error naming the file and the line", not ok and tostring(err):find(":2: not a JSON object", 1, true) ~= nil, err)
    for _, bad in ipairs({ "[1,2]", "[]", "7", '"x"', "true", "null" }) do
        H.write_file(path, '{"a":1}\n' .. bad .. "\n")
        local bok, berr = pcall(lib.read_jsonl, path)
        check(("non-object JSON (%s) fails on line 2"):format(bad),
            not bok and tostring(berr):find(":2: not a JSON object", 1, true) ~= nil, berr)
    end
    H.write_file(path, '{"a":1}\n{}\n')
    check("an empty JSON object is accepted", #lib.read_jsonl(path) == 2)
    os.remove(path)
    check("a missing file is an error", not pcall(lib.read_jsonl, path))
    check("…unless missing_ok, then it is empty", #lib.read_jsonl(path, { missing_ok = true }) == 0)
end)

section("median", function()
    check("odd count", lib.median({ 3, 1, 2 }) == 2)
    check("even count: the mean of the two middle values", lib.median({ 4, 1, 3, 2 }) == 2.5)
    check("none: nil", lib.median({}) == nil)
    local t = { 5, 1, 4 }
    lib.median(t)
    check("the input is not sorted in place", t[1] == 5 and t[2] == 1 and t[3] == 4)
end)

section("text for a terminal", function()
    local s = lib.screen("ok\27[2J\27]0;title\7 done\r\nnext\tcol\0end")
    check("escape, bell, carriage return and NUL become '?'", not s:find("[\27\7\r%z]") and s:find("ok?[2J?]0;title? done?", 1, true) ~= nil, s)
    check("line breaks and tabs stay", s:find("\nnext\tcol", 1, true) ~= nil)
    local c1 = lib.screen("a\194\1552J\194\1570;pwn\194\156\194\128\194\159b")
    check("UTF-8 C1 control characters become '?'", c1 == "a?2J?0;pwn???b", c1)
    check("non-breaking space and UTF-8 are unchanged", lib.screen("a\194\160b café — naïve") == "a\194\160b café — naïve")
    check("nil is an empty string", lib.screen(nil) == "")
end)

T.finish()
