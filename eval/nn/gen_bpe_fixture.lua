#!/usr/bin/env luajit
-- eval/nn/gen_bpe_fixture.lua — development only, never shipped (plan Phase 6.4).
--
-- Records what llama.cpp itself gives for eval/nn/bpe_corpus.lua's texts, so eval/tests/test_nn_bpe.lua can check
-- luamemo.nn.bpe id for id in CI, with no model downloaded and no binary in the repository:
--
--   eval/fixtures/bpe/vocab.json    a byte-level BPE vocabulary of our own (nothing of a model's is copied): merges
--                                   learned here from the corpus (seeded, MERGES of them), GPT-2's 256 byte symbols
--                                   but a few (so some bytes have no token), special tokens of every type (control,
--                                   user-defined, unknown, unused; one a prefix of another), an empty token, a merge
--                                   listed twice, a merge with no space, merges whose result is not a token
--   eval/fixtures/bpe/expected.txt  one line per text: SHA-256 (first 16 hex digits) of llama.cpp's ids with
--                                   add_special and parse_special off, of its ids with both on, and of its
--                                   pre-tokenizer pieces (byte-encoded), as llama_ref and unicode_check print them
--
-- The two tools are dev builds over libllama: llama_ref is eval/nn/llama_ref.c (eval/nn/llama_ref.sh builds it);
-- unicode_check is kept outside the repository with the other engine references
-- (~/.claude/projects/-root-projects-luamemo/spike-lua-engine/unicode_check.cpp says how it is built). They are named
-- here, never searched for.
--
--   luajit eval/nn/gen_bpe_fixture.lua --llama-ref PATH --unicode-check PATH [--check-only]
--       --check-only: compares what it would write with the committed files; writes nothing in the repository

package.path = "./?.lua;" .. package.path
local json = require("luamemo.json")
local bpe = require("luamemo.nn.bpe")
local sodium = require("luamemo.native.sodium")
local W = require("eval.nn.gguf_write")
local corpus = require("eval.nn.bpe_corpus")
local util = require("luamemo.util")

local REPO = "."
local FIXDIR = REPO .. "/eval/fixtures/bpe"
local MERGES = 600
local DROPPED_BYTES = { 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF, 0xC0, 0xC1 }  -- never valid UTF-8
local SPECIALS = {   -- text, token type (llama_token_type)
    { "<|endoftext|>", 3 }, { "<|im_start|>", 3 }, { "<|im_end|>", 3 }, { "<tool>", 4 }, { "<unk>", 2 },
    { "<|im", 4 }, { "", 1 }, { "<old>", 5 },
}

local args = {}
do
    local i = 1
    while i <= #arg do
        local a = arg[i]
        if a == "--check-only" then args.check = true
        elseif (a == "--llama-ref" or a == "--unicode-check") and arg[i + 1] then args[a] = arg[i + 1]; i = i + 1
        else io.stderr:write("usage: gen_bpe_fixture.lua --llama-ref PATH --unicode-check PATH [--check-only]\n"); os.exit(2) end
        i = i + 1
    end
    if not args["--llama-ref"] or not args["--unicode-check"] then
        io.stderr:write("usage: gen_bpe_fixture.lua --llama-ref PATH --unicode-check PATH [--check-only]\n"); os.exit(2)
    end
end

-- GPT-2's bytes_to_unicode (luamemo.nn.bpe's; llama.cpp's answers check it)
local BYTE_ENC = {}
for b = 0, 255 do BYTE_ENC[b] = bpe._byte_symbols(string.char(b)) end

-- ── the vocabulary ──────────────────────────────────────────────────────────────────────────────────────────────
local texts = corpus.texts(REPO)

-- byte-encoded pieces (the pre-tokenizer's) with their counts
local words = {}
for _, t in ipairs(texts) do
    for _, p in ipairs(bpe._pre("smollm", t)) do
        if #p <= 64 then
            local w = words[p]
            if not w then
                local syms = {}
                for k = 1, #p do syms[k] = BYTE_ENC[p:byte(k)] end
                w = { syms = syms, n = 0 }
                words[p] = w
            end
            w.n = w.n + 1
        end
    end
end
local wlist = {}
for p, w in pairs(words) do wlist[#wlist + 1] = { key = p, syms = w.syms, n = w.n } end
table.sort(wlist, function(a, b) return a.key < b.key end)

-- classic BPE training: merge the most frequent pair (ties: the smaller "left right" string), MERGES times
local merges = {}
for _ = 1, MERGES do
    local count = {}
    for _, w in ipairs(wlist) do
        local s = w.syms
        for k = 1, #s - 1 do
            local key = s[k] .. " " .. s[k + 1]
            count[key] = (count[key] or 0) + w.n
        end
    end
    local best, bestn
    for key, n in pairs(count) do
        if not best or n > bestn or (n == bestn and key < best) then best, bestn = key, n end
    end
    if not best then break end
    merges[#merges + 1] = best
    local a, b = best:match("^(%S+) (%S+)$")
    for _, w in ipairs(wlist) do
        local s, o, k = w.syms, {}, 1
        while k <= #s do
            if k < #s and s[k] == a and s[k + 1] == b then o[#o + 1] = a .. b; k = k + 2
            else o[#o + 1] = s[k]; k = k + 1 end
        end
        w.syms = o
    end
end

local tokens, types = {}, {}
for _, sp in ipairs(SPECIALS) do tokens[#tokens + 1] = sp[1]; types[#types + 1] = sp[2] end
local dropped = {}
for _, b in ipairs(DROPPED_BYTES) do dropped[b] = true end
for b = 0, 255 do
    if not dropped[b] then tokens[#tokens + 1] = BYTE_ENC[b]; types[#types + 1] = 1 end
end
local have = {}
for _, t in ipairs(tokens) do have[t] = true end
for i, m in ipairs(merges) do
    local merged = m:gsub(" ", "")
    if i % 97 ~= 0 and not have[merged] then        -- every 97th merge's result is left out of the vocabulary
        tokens[#tokens + 1] = merged; types[#types + 1] = 1; have[merged] = true
    end
end
local file_merges = {}
for _, m in ipairs(merges) do file_merges[#file_merges + 1] = m end
file_merges[#file_merges + 1] = merges[3]          -- listed again: the first listing's rank holds
file_merges[#file_merges + 1] = "nospace"          -- llama.cpp reads it as the pair ("", "")
local vocab = {
    note = "A byte-level BPE vocabulary made by eval/nn/gen_bpe_fixture.lua from eval/nn/bpe_corpus.lua's texts; "
        .. "not any model's.",
    tokens = tokens, token_type = types, merges = file_merges,
    bos_token_id = 0, eos_token_id = 2, add_bos_token = true, add_eos_token = true,
}

local gguf_spec = corpus.vocab_gguf   -- the GGUF llama.cpp reads; the test writes the same one

-- ── llama.cpp's answers ─────────────────────────────────────────────────────────────────────────────────────────
local tmp = assert(io.popen("mktemp -d")):read("*l")
local function q(s) return util.shell_quote(s) end
local function write(path, s) local f = assert(io.open(path, "wb")); f:write(s); f:close() end
local function lines_of(cmd)
    local p = assert(io.popen(cmd))
    local out = {}
    for l in p:lines() do out[#out + 1] = l end
    local ok = p:close()
    if not ok then io.stderr:write("failed: " .. cmd .. "\n"); os.exit(1) end
    return out
end
write(tmp .. "/vocab.gguf", W.bytes(gguf_spec(vocab)))
write(tmp .. "/texts.bin", table.concat(texts, "\0"))
local ids0 = lines_of(q(args["--llama-ref"]) .. " tokenize " .. q(tmp .. "/vocab.gguf") .. " " .. q(tmp .. "/texts.bin")
                      .. " --add 0 --special 0")
local ids1 = lines_of(q(args["--llama-ref"]) .. " tokenize " .. q(tmp .. "/vocab.gguf") .. " " .. q(tmp .. "/texts.bin")
                      .. " --add 1 --special 1")
local pieces = lines_of(q(args["--unicode-check"]) .. " split smollm " .. q(tmp .. "/texts.bin"))
os.execute("rm -rf " .. q(tmp))
for _, l in ipairs({ ids0, ids1, pieces }) do
    if #l ~= #texts then io.stderr:write(("%d answers for %d texts\n"):format(#l, #texts)); os.exit(1) end
end

local function h(s)
    return (sodium.sha256(s):sub(1, 8):gsub(".", function(c) return ("%02x"):format(c:byte()) end))
end
local exp = { ("# %d texts: sha256[:16] of llama.cpp's ids (add 0, special 0), ids (add 1, special 1), "
               .. "pre-tokenizer pieces (hex, space-separated)"):format(#texts) }
for i = 1, #texts do exp[#exp + 1] = h(ids0[i]) .. " " .. h(ids1[i]) .. " " .. h(pieces[i]) end
-- vocab.json written in a fixed layout (luamemo.json's two backends order keys and escape "/" differently, and
-- --check-only compares bytes)
local function jstr(s)
    return '"' .. s:gsub('[%c"\\]', function(c)
        if c == '"' then return '\\"' elseif c == "\\" then return "\\\\" end
        return ("\\u%04x"):format(c:byte())
    end) .. '"'
end
local function jlist(list, enc)
    local o = {}
    for i, v in ipairs(list) do o[i] = enc(v) end
    return "[" .. table.concat(o, ", ") .. "]"
end
local vocab_json = table.concat({
    "{",
    '  "note": ' .. jstr(vocab.note) .. ",",
    '  "bos_token_id": ' .. vocab.bos_token_id .. ', "eos_token_id": ' .. vocab.eos_token_id .. ",",
    '  "add_bos_token": ' .. tostring(vocab.add_bos_token) .. ', "add_eos_token": ' .. tostring(vocab.add_eos_token) .. ",",
    '  "tokens": ' .. jlist(tokens, jstr) .. ",",
    '  "token_type": ' .. jlist(types, tostring) .. ",",
    '  "merges": ' .. jlist(file_merges, jstr),
    "}",
}, "\n") .. "\n"
assert(json.decode(vocab_json).tokens[#tokens] == tokens[#tokens], "vocab.json does not read back")
local files = {
    [FIXDIR .. "/vocab.json"] = vocab_json,
    [FIXDIR .. "/expected.txt"] = table.concat(exp, "\n") .. "\n",
}

if args.check then
    local same = true
    for path, text in pairs(files) do
        local f = io.open(path, "rb")
        local cur = f and f:read("*a")
        if f then f:close() end
        if cur ~= text then same = false; print(path .. ": DIFFERS from what the generator writes") end
    end
    if same then print("bpe fixture: matches") end
    os.exit(same and 0 or 1)
end
os.execute("mkdir -p " .. q(FIXDIR))
for path, text in pairs(files) do write(path, text); print("wrote " .. path) end
print(("%d texts, %d tokens, %d merges"):format(#texts, #tokens, #file_merges))
