-- eval/nn/static_check.lua — development only (plan Phase 5.3): luamemo.embedders.static against Model2Vec's own vectors
-- (eval/nn/static_ref.py), text for text.
--
--   luajit eval/nn/static_check.lua MODEL_DIR TEXTS.jsonl REF.jsonl [--max-tokens N]
--
-- Prints counts only: texts, the lowest cosine, how many fall under 0.9999, the line numbers of the first few, and
-- how many vectors are zero on both sides (no known token). Exit 1 when any text is under 0.9999 or a zero vector
-- differs. Never prints a text (real memories stay in eval-data/).

package.path = "./?.lua;./?/init.lua;" .. package.path
local json = require("luamemo.json")
local static = require("luamemo.embedders.static")

local args = arg
local dir, texts, ref = args[1], args[2], args[3]
if not (dir and texts and ref) then io.stderr:write("usage: luajit eval/nn/static_check.lua MODEL_DIR TEXTS.jsonl REF.jsonl [--max-tokens N]\n"); os.exit(2) end
local max_tokens
for i = 4, #args do if args[i] == "--max-tokens" then max_tokens = tonumber(args[i + 1]) end end
local model = assert(static.load(dir, { max_tokens = max_tokens }))

local want = {}
for line in io.lines(ref) do local r = json.decode(line); want[r.i] = r.vector end

local n, low, under, zeros, zero_bad, first = 0, 2, 0, 0, 0, {}
local i = 0
for line in io.lines(texts) do
    i = i + 1
    local got, w = model:embed(json.decode(line).text), want[i]
    local dot, gg, ww = 0, 0, 0
    for j = 1, model.dim do dot = dot + got[j] * w[j]; gg = gg + got[j] * got[j]; ww = ww + w[j] * w[j] end
    n = n + 1
    if gg == 0 or ww == 0 then
        if gg == 0 and ww == 0 then zeros = zeros + 1 else zero_bad = zero_bad + 1; first[#first + 1] = i end
    else
        local cos = dot / math.sqrt(gg * ww)
        if cos < low then low = cos end
        if cos < 0.9999 then under = under + 1; if #first < 10 then first[#first + 1] = i end end
    end
end
print(("texts %d · lowest cosine %.7f · under 0.9999: %d · zero on both sides %d · zero on one side %d · first lines: %s")
    :format(n, low, under, zeros, zero_bad, table.concat(first, ",")))
os.exit((under == 0 and zero_bad == 0) and 0 or 1)
