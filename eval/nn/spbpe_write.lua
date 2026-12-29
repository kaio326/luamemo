-- eval/nn/spbpe_write.lua — a Hugging Face tokenizer.json of Gemma 4's kind as the tables luamemo.nn.spbpe reads (its
-- header describes them). Never shipped: for eval/tests/test_nn_spbpe.lua, and for the converter of the model's file
-- (plan 8.7c, not written yet). The same input gives the same bytes.
--
--   W.tables(t, marks)  → tensors, metadata | nil, why
--       t: the tokenizer.json, decoded (luamemo.json) · marks: { ends = { ids }, bos = id | nil }, from the model's
--       generation_config.json
--       tensors: { { name, dtype, shape, bytes }, … } and metadata { tokenizer = JSON }: what
--       eval/nn/safetensors_write.lua's bytes() takes
--   W.PIPELINE, W.MODEL   what Google's file says about how a text is read, as the JSON text of its fields, and of those
--                       of its `model` beside the vocabulary and the merges: the one place that has it.
--                       eval/nn/gen_spbpe_fixture.lua compares it with Google's file and writes it into the fixture's
--
-- Only the pipeline spbpe.lua implements is written; anything else the file asks for is refused by name, never dropped.

local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local util = require("luamemo.util")
local spbpe = require("luamemo.nn.spbpe")

local W = {}

W.PIPELINE = [[
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
  "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {}},
  "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
    {"type": "ByteFallback"}, {"type": "Fuse"}]}]]
W.MODEL = [["type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null,
    "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": false]]

local PIPELINE = assert(json.decode("{" .. W.PIPELINE .. "}"))
local WIDE = 2 ^ 32              -- above every id: a merge's left and right part in one number

local function absent(v) return v == nil or v == json.null end
local function is_table(v) return type(v) == "table" and v ~= json.null end      -- (dkjson's null is a table)

-- Why the file is not one spbpe.lua computes | nil. (The normalizer, the pre-tokenizer, which may be missing, and the
-- decoder must be PIPELINE's; of the rest, what would change the ids.)
local function unsupported(t)
    if not util.same_value(t.normalizer, PIPELINE.normalizer) then return "its normalizer is not the space written as ▁" end
    -- (after that normalizer there is no space left to split at)
    if not absent(t.pre_tokenizer) and not util.same_value(t.pre_tokenizer, PIPELINE.pre_tokenizer) then
        return "its pre-tokenizer is not the split at spaces"
    end
    if not util.same_value(t.decoder, PIPELINE.decoder) then return "its decoder is not ▁ as a space and the bytes' tokens" end
    if not absent(t.truncation) or not absent(t.padding) then return "it cuts or pads what it reads" end
    if not absent(t.post_processor) then
        for _, part in ipairs(t.post_processor.single or {}) do
            if type(part) ~= "table" or not part.Sequence then return "its post-processor adds tokens" end
        end
        if t.post_processor.type ~= "TemplateProcessing" then return "its post-processor is not a template" end
    end
    local m = t.model
    if type(m) ~= "table" or m.type ~= "BPE" then return "its model is not BPE" end
    if m.byte_fallback ~= true then return "its model has no byte fallback" end
    if m.ignore_merges == true or not absent(m.dropout) then return "its model skips merges" end
    if not absent(m.continuing_subword_prefix) or not absent(m.end_of_word_suffix) then
        return "its model marks the parts of words"
    end
    if not is_table(m.vocab) or not is_table(m.merges) then return "it holds no vocabulary or no merges" end
end

-- The tokens' texts in id order, and where each starts: at[id], at[#texts] the end | nil, why
local function texts_of(vocab)
    local by_id, n = {}, 0
    for token, id in pairs(vocab) do
        if type(token) ~= "string" or type(id) ~= "number" or id < 0 or id ~= math.floor(id) then
            return nil, "its vocabulary holds an entry that is not a token and its id"
        end
        if by_id[id] then return nil, ("its tokens %q and %q have one id"):format(by_id[id], token) end
        by_id[id], n = token, n + 1
    end
    local texts, at, size = {}, {}, 0
    for id = 0, n - 1 do
        if not by_id[id] then return nil, ("no token has the id %d: the ids are not 0 to %d"):format(id, n - 1) end
        texts[id + 1], at[id], size = by_id[id], size, size + #by_id[id]
    end
    at[n] = size
    return texts, at
end

-- The added tokens' ids | nil, why. (One that is found in a text by other rules, or that could overlap another, would be
-- read otherwise.)
local function special_ids(added, vocab)
    local ids = {}
    for i, a in ipairs(added) do
        if a.special ~= true or a.normalized ~= false or a.lstrip or a.rstrip or a.single_word
            or not tostring(a.content):find(spbpe.SPECIAL) then
            return nil, ("its added token %s is not a special token <…> read as it is written"):format(tostring(a.content))
        end
        if vocab[a.content] ~= a.id then return nil, ("its added token %s is not in the vocabulary under its id"):format(a.content) end
        ids[i] = a.id
    end
    return ids
end

-- The merges by left part, then right part → { left (from 0), right, rank, into }: spbpe.lua's tables | nil, why
local function merge_tables(merges, vocab, n)
    local rank_of, into, keys = {}, {}, {}
    for i, e in ipairs(merges) do
        local a, b
        if type(e) == "table" then a, b = e[1], e[2] else a, b = tostring(e):match("^(.[^ ]*) (.+)$") end
        local l, r = vocab[a or ""], vocab[b or ""]
        local made = l and r and vocab[a .. b]
        if not made then return nil, ("its merge %d is not of two tokens into a third"):format(i - 1) end
        local key = l * WIDE + r
        if rank_of[key] then return nil, ("its merges %d and %d are the same"):format(rank_of[key], i - 1) end
        rank_of[key], into[i], keys[i] = i - 1, made, key
    end
    table.sort(keys)
    local left, right, rank, below = {}, {}, {}, 0
    for id = 0, n do                                 -- left[id]: how many merges have a left part below it
        while keys[below + 1] and keys[below + 1] < id * WIDE do below = below + 1 end
        left[id] = below
    end
    for k, key in ipairs(keys) do right[k], rank[k] = key % WIDE, rank_of[key] end
    return { left = left, right = right, rank = rank, into = into }
end

local function u32(list, first, n)   -- list[first .. first + n - 1] as little-endian bytes
    local b = ffi.new("uint32_t[?]", n)
    for i = 0, n - 1 do b[i] = list[first + i] end
    return ffi.string(b, 4 * n)
end

function W.tables(t, marks)
    local function refuse(why) return nil, "spbpe_write: " .. why end
    local why = type(t) ~= "table" and "not a tokenizer.json" or unsupported(t)
    if why then return refuse(why) end
    local texts, at = texts_of(t.model.vocab)
    if not texts then return refuse(at) end
    local n = #texts
    local special, not_special = special_ids(t.added_tokens or {}, t.model.vocab)
    if not special then return refuse(not_special) end
    local merges, no_merges = merge_tables(t.model.merges, t.model.vocab, n)
    if not merges then return refuse(no_merges) end
    local function is_id(v) return type(v) == "number" and texts[v + 1] ~= nil end
    for _, id in ipairs(marks.ends) do
        if not is_id(id) then return refuse(("the end %s is not a token id"):format(tostring(id))) end
    end
    if marks.bos ~= nil and not is_id(marks.bos) then return refuse(("the BOS %s is not a token id"):format(tostring(marks.bos))) end

    -- (written by hand: the two JSON libraries order the fields differently, and the same input must give the same bytes)
    local function ids(list) return "[" .. table.concat(list, ",") .. "]" end
    local head = ('{"format":"%s","special":%s,"ends":%s%s}'):format(spbpe.FORMAT, ids(special), ids(marks.ends),
        marks.bos and ',"bos":' .. marks.bos or "")
    local m, text = #merges.right, table.concat(texts)
    return {
        { name = "tokenizer.at", dtype = "U32", shape = { n + 1 }, bytes = u32(at, 0, n + 1) },
        { name = "tokenizer.left", dtype = "U32", shape = { n + 1 }, bytes = u32(merges.left, 0, n + 1) },
        { name = "tokenizer.right", dtype = "U32", shape = { m }, bytes = u32(merges.right, 1, m) },
        { name = "tokenizer.rank", dtype = "U32", shape = { m }, bytes = u32(merges.rank, 1, m) },
        { name = "tokenizer.into", dtype = "U32", shape = { m }, bytes = u32(merges.into, 1, m) },
        { name = "tokenizer.text", dtype = "U8", shape = { #text }, bytes = text },
    }, { tokenizer = head }
end

return W
