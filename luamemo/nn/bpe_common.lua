-- luamemo.nn.bpe_common — what luamemo's two BPE tokenizers share (plan 8.7a): luamemo.nn.bpe (byte-level, GPT-2's
-- kind) and luamemo.nn.spbpe (characters with byte fallback, Gemma's kind).
--
--   common.fragments(text, specials)      → the text cut at the special tokens written in it: a list of strings (the text
--                                           between them) and numbers (a special token's id), in the text's order
--   common.merge(syms, n, rank_of, join)  → m: BPE's merges over the symbols syms[1..n], in place; what remains is
--                                           syms[1..m]

local bit = require("bit")

local find, sub, rshift = string.find, string.sub, bit.rshift

local M = {}

-- The string s, cut wherever the special token sp is written in it, added to the list out.
local function cut(out, s, sp)
    local from = 1
    while true do
        local a, b = find(s, sp.text, from, true)
        if a ~= from and from <= #s then out[#out + 1] = sub(s, from, (a or 0) - 1) end
        if not a then return end
        out[#out + 1], from = sp.id, b + 1
    end
end

-- specials: { { text = …, id = … }, … }, no text empty, in the order they are looked for: the longer first where one can
-- be a part of another.
function M.fragments(text, specials)
    local frags = { text }
    for _, sp in ipairs(specials) do
        if find(text, sp.text, 1, true) then
            local out = {}
            for _, f in ipairs(frags) do
                if type(f) == "string" then cut(out, f, sp) else out[#out + 1] = f end
            end
            frags = out
        end
    end
    return frags
end

-- A binary heap of numbers, the smallest at h[1]; n: its size (after a push, before a pop).
local function push(h, n, v)
    while n > 1 do
        local up = rshift(n, 1)
        if h[up] <= v then break end
        h[n] = h[up]
        n = up
    end
    h[n] = v
end

local function pop(h, n)
    local top, v, i = h[1], h[n], 1
    n = n - 1
    while 2 * i <= n do
        local c = 2 * i
        if c < n and h[c + 1] < h[c] then c = c + 1 end
        if h[c] >= v then break end
        h[i] = h[c]
        i = c
    end
    h[i] = v
    return top
end

-- Of all neighbours that may merge, the pair of the lowest rank first, the leftmost on a tie, until no pair may: the
-- order of llama.cpp's and of Hugging Face's queue.
--   rank_of(a, b)     the rank of the neighbours a, b: a whole number from 0, nil when they do not merge. No two pairs
--                     share a rank.
--   join(rank, a, b)  the symbol they become
-- A pair is queued as one number, rank · (n + 1) + the place of its left symbol (exact below 2^53). It is out of date when
-- the pair at that place has another rank by then, or none: a symbol only ever grows, so a pair never comes back.
function M.merge(syms, n, rank_of, join)
    local after, before, rank = {}, {}, {}        -- each symbol's neighbours (0, n + 1: none), its pair's rank (-1: none)
    local heap, size, width = {}, 0, n + 1
    local function look(p)
        local q = after[p]
        local r = q <= n and rank_of(syms[p], syms[q]) or -1
        rank[p] = r
        if r >= 0 then size = size + 1; push(heap, size, r * width + p) end
    end
    for i = 1, n do after[i], before[i] = i + 1, i - 1 end
    for i = 1, n do look(i) end
    while size > 0 do
        local e = pop(heap, size)
        size = size - 1
        local p = e % width
        local r = (e - p) / width
        if rank[p] == r then
            local q = after[p]
            syms[p] = join(r, syms[p], syms[q])
            rank[q] = -1
            after[p] = after[q]
            if after[q] <= n then before[after[q]] = p end
            look(p)
            if before[p] >= 1 then look(before[p]) end
        end
    end
    local m, p = 0, 1                              -- (the first symbol is never the right one of a pair: it remains)
    while p <= n do
        m = m + 1
        syms[m] = syms[p]
        p = after[p]
    end
    for i = m + 1, n do syms[i] = nil end
    return m
end

return M
