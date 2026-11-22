-- eval/lib.lua — small helpers the eval runners and tools share, so each has one definition (development only; part
-- of the eval kit that `memo eval` installs, since kit runners use it).
--
--   local lib = require("eval.lib")
--   lib.rng(seed)          → next(n): a seeded integer in 1..n (Lehmer / MINSTD; no shared math.random state)
--   lib.uniform(seed)      → next(): a seeded number in (0, 1), the same sequence
--   lib.shuffle(list, rng) → a new list, Fisher–Yates with that source
--   lib.read_jsonl(path, opts) → rows (JSON Lines); opts.missing_ok: a missing file is {} instead of an error
--   lib.median(values)     → the median (the mean of the two middle values for an even count); nil for none
--   lib.screen(text)       → text safe to print on a terminal: control characters (escape sequences) become "?",
--                            line breaks and tabs kept
--
-- "The same seed gives the same result" across runners depends on these being bit-identical: change them only with
-- every runner's results in mind.

local json = require("luamemo.json")

local M = {}

local P = 2147483647                                               -- 2^31 - 1, the MINSTD modulus

local function lehmer(seed)
    local state = (tonumber(seed) or 1) % P
    if state == 0 then state = 1 end                               -- (0 would stay 0 forever)
    return function()
        state = (state * 48271) % P
        return state
    end
end

function M.rng(seed)
    local step = lehmer(seed)
    return function(n) return (step() % n) + 1 end
end

function M.uniform(seed)
    local step = lehmer(seed)
    return function() return step() / P end
end

function M.shuffle(list, rng)
    local out = {}
    for i = 1, #list do out[i] = list[i] end
    for i = #out, 2, -1 do
        local j = rng(i)
        out[i], out[j] = out[j], out[i]
    end
    return out
end

--- Every non-blank line decoded; a line that is not JSON is an error naming the file and the line (a corrupt data
--- file must not shrink a result quietly).
function M.read_jsonl(path, opts)
    local f = io.open(path, "r")
    if not f then
        if opts and opts.missing_ok then return {} end
        error("cannot open " .. tostring(path), 2)
    end
    local rows, n = {}, 0
    for line in f:lines() do
        n = n + 1
        if line:find("%S") then
            local ok, row
            if line:match("^%s*{") then ok, row = pcall(json.decode, line) end
            if not ok or type(row) ~= "table" then
                f:close()
                error(("%s:%d: not a JSON object"):format(path, n), 2)
            end
            rows[#rows + 1] = row
        end
    end
    f:close()
    return rows
end

function M.median(values)
    local n = #values
    if n == 0 then return nil end
    local s = {}
    for i = 1, n do s[i] = values[i] end
    table.sort(s)
    if n % 2 == 1 then return s[(n + 1) / 2] end
    return (s[n / 2] + s[n / 2 + 1]) / 2
end

function M.screen(text)
    return (tostring(text or ""):gsub("[%z\1-\8\11-\31\127]", "?"):gsub("\194[\128-\159]", "?"))
end

return M
