-- eval/summarizer_bench.lua — which model should summarize by default: the in-process gemma-4 or Ollama's?
--
--   luajit eval/summarizer_bench.lua --db bench-100k.db [--batches 12] [--size 6] [--backend both|gguf|ollama]
--        [--gguf-model PATH] [--ollama-model gemma4:e4b] [--ollama-url URL] [--out r.json] [--read NAME]
--
-- The same batches of real memories (consecutive sections of the owner's own notes in the corpus: planner, change-log,
-- research, per-project notes — read locally, never sent anywhere) go through each backend with the SAME prompt
-- (summarizers/_common.summary_prompt) and the SAME parser, and for each batch it measures
--   seconds       wall time of the call (the in-process model's load is reported apart)
--   parsed        the output is a JSON object with a title and a body (strict: the whole output; lenient: the
--                 first {…} in it — what an adapter without constrained decoding would have to do)
--   coverage      the share of the sources' salient tokens (numbers, identifiers, file names, camelCase, ALLCAPS)
--                 that the summary keeps
--   invented      the share of the summary's salient tokens found in NO source (a hallucination proxy)
--   ratio         summary length / source length
--   per100        salient tokens kept per 100 characters of summary (coverage rewards length; this does not)
-- --read NAME writes every batch's sources and summary, for a person to read and mark what is reversed or false
-- (no metric sees a flipped meaning: plan Phase 3.3), to $XDG_DATA_HOME/luamemo/eval-data/summaries/NAME.md (0600,
-- in a 0700 directory, outside the repository: the text is the owner's own notes).
-- Decision rule (docs: copilot-planer, Phase 20.1b): the backend whose coverage and invented rate are no worse than
-- the other's beyond noise; on a tie the faster; on a tie again the in-process one (no server to run).

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local json   = require("luamemo.json")
local util   = require("luamemo.util")
local socket = require("socket")

local args = { db = nil, batches = 12, size = 6, backend = "both", out = nil,
               ollama_model = "gemma4:e4b", ollama_url = "http://127.0.0.1:11434/api/generate",
               gguf_model = util.env("MEMO_GEN_MODEL") }
do
    local i = 1
    while i <= #arg do
        local a, v = arg[i], arg[i + 1]
        if a == "--db" then args.db = v
        elseif a == "--batches" then args.batches = tonumber(v)
        elseif a == "--size" then args.size = tonumber(v)
        elseif a == "--backend" then args.backend = v
        elseif a == "--out" then args.out = v
        elseif a == "--gguf-model" then args.gguf_model = v
        elseif a == "--ollama-model" then args.ollama_model = v
        elseif a == "--ollama-url" then args.ollama_url = v
        elseif a == "--read" then
            args.read = v
            -- (a plain name: the file goes to eval-data, never a path a typo could put in the repository)
            if not (v and v:match("^[%w][%w._-]*$")) then io.stderr:write("--read takes a name (letters, digits, . _ -)\n"); os.exit(2) end
        else io.stderr:write("unknown arg: " .. tostring(a) .. "\n"); os.exit(2) end
        i = i + 2
    end
end
assert(args.db, "--db is required")
assert(require("corpus.build").is_bench_path(args.db))

-- ── the batches ──────────────────────────────────────────────────────────────

local src = assert(require("luamemo.db").open(args.db, { readonly = true }))
local rows = src.query("SELECT scope, title, body FROM lm_memories WHERE scope LIKE 'repo:%' AND "
    .. "json_extract(metadata, '$.role') IN ('planner', 'changelog', 'research', 'note', 'rules') ORDER BY scope, id") or {}
src.close()
local chunks, cur = {}, {}
for _, r in ipairs(rows) do
    if #cur > 0 and cur[1].scope ~= r.scope then cur = {} end
    cur[#cur + 1] = r
    if #cur == args.size then chunks[#chunks + 1] = cur; cur = {} end
end
assert(#chunks >= args.batches, "only " .. #chunks .. " batches of " .. args.size .. " in the notes")
local batches, stride = {}, math.floor(#chunks / args.batches)
for i = 1, args.batches do batches[i] = chunks[(i - 1) * stride + 1] end

-- ── what a summary keeps ─────────────────────────────────────────────────────

-- The salient tokens of a text: numbers, identifiers with an underscore or a dot, file names, camelCase, ALLCAPS —
-- the very rule the fold review applies, so what is measured here is what the review would check.
local salient = require("luamemo.fold").salient

local function score(batch, summary)
    local sources = {}
    local total_len = 0
    for _, m in ipairs(batch) do
        for k in pairs(salient((m.title or "") .. " " .. (m.body or ""))) do sources[k] = true end
        total_len = total_len + #(m.body or "")
    end
    local mine = salient((summary.title or "") .. " " .. (summary.body or ""))
    local n_src, kept, n_mine, invented = 0, 0, 0, 0
    for k in pairs(sources) do n_src = n_src + 1; if mine[k] then kept = kept + 1 end end
    for k in pairs(mine) do n_mine = n_mine + 1; if not sources[k] then invented = invented + 1 end end
    -- (per100: facts kept per 100 characters of summary — "coverage" alone rewards length: a summary twice as long
    -- keeps more, and SmolLM2-360M's lead in the spike was mostly that, plan P7)
    local chars = #(summary.title or "") + #(summary.body or "")
    return { coverage = n_src > 0 and kept / n_src or 0, invented = n_mine > 0 and invented / n_mine or 0,
             ratio = total_len > 0 and #(summary.body or "") / total_len or 0,
             per100 = chars > 0 and kept / chars * 100 or 0 }
end

-- ── the backends ─────────────────────────────────────────────────────────────

local common = require("luamemo.summarizers._common")

-- (a summary as luamemo accepts one, _common.summary_of: the prompt's echoed `"..."` placeholders are no summary —
-- they once counted as "parsed")
local function parse_strict(text)
    return (common.summary_of(json.decode(text)))
end
-- (lenient: the in-process summarizer's own parser — the first {…} of the answer — so "parsed" is what it stores)
local parse_lenient = require("luamemo.summarizers.gguf")._parse

local backends = {}

backends.ollama = {
    name = "Ollama " .. args.ollama_model,
    run = function(batch)
        local t0 = socket.gettime()
        local sum, err = require("luamemo.summarizers.ollama").summarize(batch,
            { summarizer_url = args.ollama_url, summarizer_model = args.ollama_model, summarizer_timeout_ms = 900000 })
        return { secs = socket.gettime() - t0, strict = sum, lenient = sum, err = err }
    end,
}

-- The model's prompts go in its own chat format, as luamemo's summarizer writes them (generate.markup and wrap):
-- a bench that wrote its own markers once measured a model fed another model's format (plan W2).
local gguf_cfg = { gen_model = args.gguf_model, gen_n_ctx = 8192, max_tokens = 700 }
local function gguf_prompt(text)   -- → prompt, format, how (exits when luamemo can't write the model's format)
    local prompt, name, how = require("luamemo.sensing.generate").prompt(text, gguf_cfg)
    if not prompt then io.stderr:write("summarizer_bench: ", tostring(name), "\n"); os.exit(1) end
    return prompt, name, how
end

backends.gguf = {
    name = "in-process " .. tostring(args.gguf_model):match("([^/]+)$"),
    setup = function(be)   -- (the format, once, for the report: what every prompt of the run is written in)
        local _, markup, how = gguf_prompt("")
        be.markup, be.markup_from = markup, how
    end,
    run = function(batch)
        local gen = require("luamemo.sensing.generate")
        local prompt = gguf_prompt(common.summary_prompt(batch))
        local t0 = socket.gettime()
        local out, err = gen.complete(prompt, gguf_cfg)
        local secs = socket.gettime() - t0
        if not out then return { secs = secs, err = err } end
        return { secs = secs, strict = parse_strict(out), lenient = parse_lenient(out), raw = out }
    end,
    warm = function()   -- (the model's load is not the cost of a summary)
        local gen = require("luamemo.sensing.generate")
        local t0 = socket.gettime()
        gen.load(gguf_cfg)
        gen.complete(gguf_prompt("say ok"), gguf_cfg, { max_tokens = 4 })
        return socket.gettime() - t0
    end,
}

-- ── run ──────────────────────────────────────────────────────────────────────

local function mean(t) local s = 0; for _, v in ipairs(t) do s = s + v end return #t > 0 and s / #t or 0 end
-- (eval/lib.lua's: the mean of the two middle values for an even count — this bench took the upper one before)
local median = require("eval.lib").median

local result = { batches = #batches, size = args.size, backends = {} }
for _, key in ipairs({ "gguf", "ollama" }) do
    if args.backend == "both" or args.backend == key then
        local be = backends[key]
        local r = { name = be.name, secs = {}, strict = 0, lenient = 0, cov = {}, inv = {}, ratio = {}, per100 = {},
                    errors = 0, outputs = {} }
        if be.setup then be.setup(be) end
        if be.warm then r.load_secs = be.warm() end
        for i, batch in ipairs(batches) do
            local o = be.run(batch)
            r.secs[#r.secs + 1] = o.secs
            if o.err then r.errors = r.errors + 1 end
            if o.strict then r.strict = r.strict + 1 end
            local best = o.strict or o.lenient
            if o.lenient then r.lenient = r.lenient + 1 end
            if best then
                local s = score(batch, best)
                r.cov[#r.cov + 1], r.inv[#r.inv + 1], r.ratio[#r.ratio + 1] = s.coverage, s.invented, s.ratio
                r.per100[#r.per100 + 1] = s.per100
            end
            r.outputs[i] = { summary = best, raw = o.raw, err = o.err }   -- (for --read; not in --out's JSON)
            io.stderr:write(("  %-34s batch %2d/%d  %6.1f s  %s\n"):format(be.name, i, #batches, o.secs,
                best and "parsed" or ("NOT parsed" .. (o.err and (": " .. tostring(o.err):sub(1, 60)) or ""))))
        end
        r.summary = { secs_mean = mean(r.secs), secs_median = median(r.secs) or 0, parsed_strict = r.strict / #batches,
                      parsed_lenient = r.lenient / #batches, coverage = mean(r.cov), invented = mean(r.inv), ratio = mean(r.ratio),
                      per100 = mean(r.per100), errors = r.errors }
        r.markup, r.markup_from = be.markup, be.markup_from   -- (the in-process model's chat format, and where it came from)
        result.backends[key] = r
        local s = r.summary
        print(("%-34s %6.1f s/batch (median %.1f)%s%s · parsed %3.0f %% strict, %3.0f %% lenient · keeps %4.1f %% of the facts (%.2f per 100 characters) · invented %4.1f %% · summary %3.0f %% of the source"):format(
            be.name, s.secs_mean, s.secs_median, r.load_secs and (" (load " .. ("%.0f"):format(r.load_secs) .. " s)") or "",
            r.markup and (" · format " .. r.markup .. " (" .. r.markup_from .. ")") or "",
            100 * s.parsed_strict, 100 * s.parsed_lenient, 100 * s.coverage, s.per100, 100 * s.invented, 100 * s.ratio))
    end
end

-- The reading file: every batch's sources and what each backend made of them, for a person to mark.
if args.read then
    local G = require("eval.golden")
    local path = G.data_dir("summaries") .. "/" .. args.read .. ".md"
    local out = { "# Summaries to read — " .. os.date("!%Y-%m-%d %H:%M UTC"),
        "", "For each summary: does it say anything the sources do not, or the opposite of what they say?",
        "Mark it on its `Marks:` line — `ok`, or `reversed: …` / `false: …` with the sentence. (plan Phase 3.3)", "" }
    for i, batch in ipairs(batches) do
        out[#out + 1] = ("## Batch %d (%s)"):format(i, batch[1].scope)
        out[#out + 1] = ""
        out[#out + 1] = "### Sources"
        for j, m in ipairs(batch) do
            out[#out + 1] = ("**[%d] %s**"):format(j, m.title or "")
            out[#out + 1] = ""
            out[#out + 1] = m.body or ""
            out[#out + 1] = ""
        end
        for _, key in ipairs({ "gguf", "ollama" }) do
            local r = result.backends[key]
            local o = r and r.outputs[i]
            if o then
                out[#out + 1] = "### Summary — " .. r.name
                out[#out + 1] = ""
                if o.summary then
                    out[#out + 1] = "**" .. tostring(o.summary.title) .. "**"
                    out[#out + 1] = ""
                    out[#out + 1] = tostring(o.summary.body)
                else
                    out[#out + 1] = "_(no summary: " .. tostring(o.err or "the answer held none") .. ")_"
                end
                out[#out + 1] = ""
                out[#out + 1] = "Marks: "
                out[#out + 1] = ""
            end
        end
    end
    assert(util.write_private(path, table.concat(out, "\n") .. "\n"))
    io.stderr:write("reading file: " .. path .. "\n")
end
for _, r in pairs(result.backends) do r.outputs = nil end   -- (real text stays out of --out's JSON)

if args.out then
    local f = assert(io.open(args.out, "w"))
    f:write(json.encode(result)); f:close()
end
