#!/usr/bin/env luajit
-- eval/nn/gen_spbpe_fixture.lua — development only, never shipped (plan 8.7a).
--
-- Records what Hugging Face's `tokenizers` gives for eval/nn/bpe_corpus.lua's sp_texts, so
-- eval/tests/test_nn_spbpe.lua can check luamemo.nn.spbpe id for id in CI, with no model downloaded:
--
--   eval/fixtures/spbpe/tokenizer.json  Gemma 4's tokenizer.json — its settings (eval/nn/spbpe_write.lua's PIPELINE and
--                                       MODEL) and its special tokens' names — with a small vocabulary of our own in the
--                                       place of the model's: the texts' most frequent characters (the others have only
--                                       their bytes' tokens) and runs of 2 to 10 characters, runs of one character
--                                       first in rank as in Gemma's, tokens no merge makes, ids in no order of rank;
--                                       the merges are the splits of a token into two tokens, as in Gemma's, but for
--                                       some left out
--   eval/fixtures/spbpe/expected.txt    one line per text: SHA-256 (first 16 hex digits) of the reference's ids with
--                                       special tokens as text, and with them read
--
-- A text with bytes that are not UTF-8 is given to the reference as luamemo.util.fix_utf8 writes it (it takes only text).
--
--   luajit eval/nn/gen_spbpe_fixture.lua --tokenizer GEMMA_TOKENIZER.json --python DEV_VENV_PYTHON [--check-only]
--       --tokenizer: Google's own file, the tokenizer.json of
--           https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers at revision
--           dd693ff40353f057ca5f07e945ad867f4afbf2ec (Apache License 2.0), SHA-256
--           cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f; one with other settings is refused
--       --python: a Python that has the `tokenizers` package
--       --check-only: compares what it would write with the committed files; writes nothing in the repository
-- Exit: 0 written / the same · 1 a step failed, or --check-only found a difference · 2 usage.

package.path = "./?.lua;" .. package.path
local json = require("luamemo.json")
local util = require("luamemo.util")
local lib = require("eval.lib")
local corpus = require("eval.nn.bpe_corpus")
local pins = require("eval.nn.pins")
local writer = require("eval.nn.spbpe_write")
local SPACE = require("luamemo.nn.spbpe").SPACE
local q = util.shell_quote

local args = pins.args("luajit eval/nn/gen_spbpe_fixture.lua --tokenizer GEMMA_TOKENIZER.json --python PYTHON [--check-only]",
    { "--tokenizer", "--python" })

local FIXDIR = "eval/fixtures/spbpe"
local TOKENS = { 450, 260, 180, 110, 70, 40, 25, 15, 10, 10 }    -- how many tokens of 1, 2, … 10 characters
local RUNS = { { "\n", 12 }, { SPACE, 12 }, { "\t", 6 } }        -- the characters whose runs are tokens, and up to which length
local UNREACHED = { "[ledger]", "<spare0>", "<spare1>", "<grid>", "</grid>", "<loud>" }      -- the tokens no merge makes

-- ── Google's file still says what is written here ───────────────────────────────────────────────────────────────
local google = json.decode(util.read_file(args["--tokenizer"]) or "")
if type(google) ~= "table" then pins.fail(args["--tokenizer"] .. " is not a tokenizer.json") end
local ours = assert(json.decode("{" .. writer.PIPELINE .. ', "model": {' .. writer.MODEL .. "}}"))
for key, want in pairs(ours) do
    assert(key == "model" or util.same_value(google[key], want), "Google's tokenizer.json has another " .. key)
end
for key, want in pairs(ours.model) do
    assert(util.same_value(google.model[key], want), "Google's tokenizer.json has another model." .. key)
end

-- ── the vocabulary ──────────────────────────────────────────────────────────────────────────────────────────────
local list, listed, special = {}, {}, {}            -- the tokens in id order; first those that no merge makes
local function add(t)
    assert(not listed[t], "a token twice: " .. t)
    list[#list + 1], listed[t] = t, true
end
for i, a in ipairs(google.added_tokens) do
    assert(a.special == true and a.normalized == false and not a.lstrip and not a.rstrip and not a.single_word)
    add(a.content)
    special[i] = a.content
end
for b = 0, 255 do add(("<0x%02X>"):format(b)) end
for _, t in ipairs(UNREACHED) do add(t) end

local texts = corpus.sp_texts(".")
local count = {}                                    -- [length in characters][text] → how often
for len = 1, #TOKENS do count[len] = {} end
for i, t in ipairs(texts) do
    texts[i] = util.fix_utf8(t)
    if #t < 1000 then                               -- (the long ones are one word many times)
        local c = {}
        for ch in texts[i]:gsub(" ", SPACE):gmatch("[%z\1-\127\194-\244][\128-\191]*") do c[#c + 1] = ch end
        for from = 1, #c do
            for len = 1, math.min(#TOKENS, #c - from + 1) do
                local g = table.concat(c, "", from, from + len - 1)
                count[len][g] = (count[len][g] or 0) + 1
            end
        end
    end
end
local token, order = {}, {}                         -- every token that is text; those of two characters and more, by rank
local function most(len, n, wanted)                 -- the n most frequent of that length (ties: the smaller text)
    local found, times = {}, count[len]
    for g in pairs(times) do if wanted(g) then found[#found + 1] = g end end
    table.sort(found, function(a, b)
        if times[a] ~= times[b] then return times[a] > times[b] end
        return a < b
    end)
    for i = 1, math.min(n, #found) do token[found[i]] = times[found[i]] end
end
most(1, TOKENS[1], function() return true end)
local longest = 0
for _, run in ipairs(RUNS) do token[run[1]], longest = 1, math.max(longest, run[2]) end
local function splits(t)                            -- the pairs of tokens that t is made of
    local out, at = {}, {}
    for p in t:gmatch("()[%z\1-\127\194-\244]") do at[#at + 1] = p end
    for i = 2, #at do
        local a, b = t:sub(1, at[i] - 1), t:sub(at[i])
        if token[a] and token[b] then out[#out + 1] = { a, b } end
    end
    return out
end
for len = 2, #TOKENS do most(len, TOKENS[len], function(g) return not listed[g] and #splits(g) > 0 end) end
for t in pairs(token) do if t:find("^.[\128-\191]*[%z\1-\127\194-\244]") then order[#order + 1] = t end end
table.sort(order, function(a, b)
    if token[a] ~= token[b] then return token[a] > token[b] end
    return a < b
end)
local first, is_run = {}, {}                        -- the runs of one character, the longest first
for len = longest, 2, -1 do
    for _, run in ipairs(RUNS) do
        if len <= run[2] then
            local t = run[1]:rep(len)
            token[t], is_run[t], first[#first + 1] = 1, true, t
        end
    end
end
for _, t in ipairs(order) do if not is_run[t] then first[#first + 1] = t end end
order = first

local merges, n = {}, 0
for i, t in ipairs(order) do
    local s = splits(t)
    for k = 1, #s do
        n = n + 1
        if #s == 1 or n % 9 ~= 0 then merges[#merges + 1] = i % 2 == 0 and s[k] or s[#s + 1 - k] end
    end
end

local rest = {}
for t in pairs(token) do rest[#rest + 1] = t end
table.sort(rest)
for _, t in ipairs(lib.shuffle(rest, lib.rng(20261227))) do add(t) end

-- ── written with a few entries to a line, so a diff stays readable ───────────────────────────────────────────────
-- A token as JSON, a character that does not show or turns the text around as its escape (the file is in the repository).
local HIDDEN = { "\194[\128-\159\173]", "\226\128[\140-\143\168-\175]", "\226\129[\160-\175]", "\239\187\191", "\239\191[\176-\191]" }
local function quoted(t)
    local s = json.encode(t)
    for _, hidden in ipairs(HIDDEN) do
        s = s:gsub(hidden, function(char)
            local a, b, c = char:byte(1, 3)
            return ("\\u%04x"):format(c and a % 16 * 4096 + b % 64 * 64 + c % 64 or a % 32 * 64 + b % 64)
        end)
    end
    return s
end
local function lines(l, one)                        -- (some to a line: a diff stays readable)
    local out = {}
    for i, v in ipairs(l) do out[i] = one(v, i) .. (i < #l and "," or "") .. (i % 8 == 0 and "\n" or " ") end
    return table.concat(out)
end
local tokenizer = "{\n" .. writer.PIPELINE .. ',\n  "added_tokens": [\n' .. lines(special, function(t, i)
    return ('{"id": %d, "content": %s, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, '
        .. '"special": true}'):format(i - 1, quoted(t))
end) .. '],\n  "model": {' .. writer.MODEL .. ', "vocab": {\n' .. lines(list, function(t, i) return quoted(t) .. ": " .. i - 1 end)
    .. '},\n    "merges": [\n' .. lines(merges, function(m) return "[" .. quoted(m[1]) .. ", " .. quoted(m[2]) .. "]" end)
    .. "]}\n}\n"

-- ── the reference's answers ─────────────────────────────────────────────────────────────────────────────────────
local tmp = pins.tmpdir()
pins.write(tmp .. "/tokenizer.json", tokenizer)
pins.write(tmp .. "/texts.bin", table.concat(texts, "\0"))
local ref = q(args["--python"]) .. " -I eval/nn/spbpe_ref.py "
local files = q(tmp .. "/tokenizer.json") .. " " .. q(tmp .. "/texts.bin")
local version = pins.lines_of(ref .. "--version")[1]
local as_text, read = pins.lines_of(ref .. files .. " text"), pins.lines_of(ref .. files .. " read")
os.execute("rm -rf " .. q(tmp))
if #as_text ~= #texts or #read ~= #texts then
    pins.fail(("%d and %d answers for %d texts"):format(#as_text, #read, #texts))
end
local out = { ("# %d texts, Hugging Face tokenizers %s: sha256[:16] of the ids with special tokens as text, and with them "
    .. "read"):format(#texts, version) }
for i = 1, #texts do out[i + 1] = pins.h16(as_text[i]) .. " " .. pins.h16(read[i]) end
print(("%d texts, %d tokens, %d merges"):format(#texts, #list, #merges))
os.exit(pins.save({
    [FIXDIR .. "/tokenizer.json"] = tokenizer,
    [FIXDIR .. "/expected.txt"] = table.concat(out, "\n") .. "\n",
}, args))
