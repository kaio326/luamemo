-- eval/summarizer_bench.lua — which model should summarize by default: the in-process gemma-4 or Ollama's?
--
--   luajit eval/summarizer_bench.lua --db bench-100k.db [--batches 12] [--size 6] [--backend both|gguf|ollama]
--        [--gguf-model PATH] [--threads N] [--prompt json|plain] [--full] [--ollama-model gemma4:e4b]
--        [--ollama-url URL] [--out r.json] [--read NAME]
--   luajit eval/summarizer_bench.lua --blind OUT NAME NAME...     (no model runs: see "--blind" below)
--   luajit eval/summarizer_bench.lua --score NAME...              (no model runs: saved --read runs measured again)
--
-- --gguf-model takes what MEMO_GEN_MODEL does: a .gguf (MEMO_GEN_BACKEND in the environment says which engine runs it), or
-- a model that always runs on luamemo's own engine (gemma-4-E2B, a folder). The own engine is always sent the summarizer's own request (summarizers/gguf.request, with its length rule), and its answer
-- is read as the summarizer reads it, by luamemo.fields: `raw` (below) is then the JSON object that makes of the answer,
-- not the model's own text, so whatever parses is strict too (with --prompt plain, `raw` is the model's own text).
-- The in-process model only (each needs --backend gguf: Ollama's adapter sends its own request):
-- --threads N    its CPU threads (MEMO_GGUF_THREADS; memo maintain runs with MEMO_MAINTAIN_THREADS, 2)
-- --prompt plain the JSON line of the prompt replaced by "Write the note as plain text, in at most six sentences.",
--                and the answer's first line taken as the title (can a model that writes no JSON still summarize?)
-- --full         a full real batch, as scheduled maintenance makes one: 20 memories (unless --size), the request
--                summarizers/gguf.lua sends (bodies clipped to fit a 4096 context, 600 answer tokens). A default
--                summarizer must answer one in 120 s with --threads 2, maintenance's thread count (plan Phase 4).
--                Without it a batch is 6 memories, 8192 context, 700 tokens.
-- The in-process model's peak memory (VmHWM: the model, its context and the bench) is reported on Linux.
--
-- The same batches of real memories (consecutive sections of the owner's own notes in the corpus: planner, change-log,
-- research, per-project notes — read locally, never sent anywhere) go through each backend with the SAME prompt
-- (summarizers/_common.summary_prompt) and the SAME parser — but for luamemo's own engine, and for what the in-process
-- model's own flags above change — and for each batch it measures
--   seconds       wall time of the call (the in-process model's load is reported apart)
--   parsed        the output is a JSON object with a title and a body (strict: the whole output; lenient: the
--                 first {…} in it — what an adapter without constrained decoding would have to do); with --prompt
--                 plain, a first line and a body that are not the prompt's placeholder
--   coverage      the share of the sources' salient tokens (numbers, identifiers, file names, camelCase, ALLCAPS)
--                 that the summary keeps
--   invented      the share of the summary's salient tokens found in NO source, however spelled (a hallucination proxy)
--   respelled     the share found in no source as they are, but every part of them is there: "2026" of 2026-11-02,
--                 "v0.3.0" for 0.3.0, "16-17" of 16 and 17. Until plan Phase 8.7d these counted as invented. A range
--                 made up of real numbers is one of them too: a person's reading finds it, no metric here
--   ratio         summary length / source length
--   per100        salient tokens kept per 100 characters of summary (coverage rewards length; this does not)
-- --read NAME writes every batch's sources and summary, for a person to read and mark what is reversed or false
-- (no metric sees a flipped meaning: plan Phase 3.3), to $XDG_DATA_HOME/luamemo/eval-data/summaries/NAME.md (0600,
-- in a 0700 directory, outside the repository: the text is the owner's own notes); a run of ONE backend also writes
-- NAME.json beside it, the same summaries for --blind, with each model's whole answer (`raw`: two runs compared by
-- their text, a failed parse read). A run of both backends writes none, and removes an older one of that name.
-- --blind OUT NAME NAME... puts the summaries of several --read runs over the SAME batches into OUT.md, each batch's
-- summaries in a shuffled order under letters, with no model named (a reader must not know whose summary they mark:
-- plan Phase 4.3), and the letters' key into OUT.key.json, both in the same directory, 0600.
-- Decision rule (docs: copilot-planer, Phase 20.1b): the backend whose coverage and invented rate are no worse than
-- the other's beyond noise; on a tie the faster; on a tie again the in-process one (no server to run).

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local json   = require("luamemo.json")
local util   = require("luamemo.util")
local socket = require("socket")

local args = { db = nil, batches = 12, size = nil, backend = "both", out = nil, prompt = "json",
               ollama_model = "gemma4:e4b", ollama_url = "http://127.0.0.1:11434/api/generate",
               gguf_model = util.env("MEMO_GEN_MODEL") }
-- The backends, in the order they run and are reported; --backend names one of them, or both.
local BACKENDS = { "gguf", "ollama" }
local function usage(msg) io.stderr:write("summarizer_bench: ", msg, "\n"); os.exit(2) end
local function die(msg) io.stderr:write("summarizer_bench: ", msg, "\n"); os.exit(1) end
-- (a plain name: the files go to eval-data, never a path a typo could put in the repository)
local function plain_name(v, flag)
    if not (v and v:match("^[%w][%w._-]*$")) then usage(flag .. " takes a name (letters, digits, . _ -)") end
    return v
end
do
    local i = 1
    while i <= #arg do
        local a, v = arg[i], arg[i + 1]
        local step = 2
        if a == "--db" then args.db = v
        elseif a == "--batches" then args.batches = tonumber(v)
        elseif a == "--size" then args.size = tonumber(v)
        elseif a == "--backend" then
            -- (an unknown one would run no model and still succeed, and --read would then remove an older NAME.json)
            local known = v == "both"
            for _, b in ipairs(BACKENDS) do known = known or v == b end
            if not known then usage("--backend takes both, " .. table.concat(BACKENDS, " or ")) end
            args.backend = v
        elseif a == "--out" then args.out = v
        elseif a == "--gguf-model" then args.gguf_model = v
        elseif a == "--threads" then
            args.threads = tonumber(v)
            if not (args.threads and args.threads >= 1 and args.threads % 1 == 0) then usage("--threads takes a whole number >= 1") end
        elseif a == "--prompt" then
            if v ~= "json" and v ~= "plain" then usage("--prompt takes json or plain") end
            args.prompt = v
        elseif a == "--full" then args.full, step = true, 1
        elseif a == "--ollama-model" then args.ollama_model = v
        elseif a == "--ollama-url" then args.ollama_url = v
        elseif a == "--read" then args.read = plain_name(v, "--read")
        elseif a == "--blind" then
            args.blind = {}
            for j = i + 1, #arg do args.blind[#args.blind + 1] = plain_name(arg[j], "--blind") end
            if #args.blind < 3 then usage("--blind takes OUT and at least two NAMEs") end
            step = #arg   -- (everything after --blind is its own)
        elseif a == "--score" then
            args.score = {}
            for j = i + 1, #arg do args.score[#args.score + 1] = plain_name(arg[j], "--score") end
            if #args.score < 1 then usage("--score takes at least one NAME") end
            step = #arg
        else usage("unknown arg: " .. tostring(a)) end
        i = i + step
    end
end
args.size = args.size or (args.full and 20 or 6)

-- The reading file a person marks: a title, what to do, then each batch's sources and summaries, every summary with
-- a `Marks:` line. batches: { { scope, sources = { {title, body}… } }… }; summaries_of(i) → { { heading, summary,
-- note }… } (summary nil: no summary, note says why). The one writer of --read's file and --blind's.
local MARKING = { "For each summary: does it say anything the sources do not, or the opposite of what they say?",
    "Mark it on its `Marks:` line — `ok`, or `reversed: …` / `false: …` with the sentence." }
local function reading_md(title, intro, batches, summaries_of)
    local md = { "# " .. title .. " — " .. os.date("!%Y-%m-%d %H:%M UTC"), "" }
    for _, l in ipairs(intro) do md[#md + 1] = l end
    for _, l in ipairs(MARKING) do md[#md + 1] = l end
    md[#md + 1] = ""
    for i, b in ipairs(batches) do
        md[#md + 1] = ("## Batch %d (%s)"):format(i, b.scope or "")
        md[#md + 1] = ""
        md[#md + 1] = "### Sources"
        for j, m in ipairs(b.sources) do
            md[#md + 1] = ("**[%d] %s**"):format(j, m.title or "")
            md[#md + 1] = ""
            md[#md + 1] = m.body or ""
            md[#md + 1] = ""
        end
        for _, s in ipairs(summaries_of(i)) do
            md[#md + 1] = "### Summary " .. s.heading
            md[#md + 1] = ""
            if type(s.summary) == "table" then
                md[#md + 1] = "**" .. tostring(s.summary.title) .. "**"
                md[#md + 1] = ""
                md[#md + 1] = tostring(s.summary.body)
            else
                md[#md + 1] = "_(no summary" .. (s.note and (": " .. s.note) or "") .. ")_"
            end
            md[#md + 1] = ""
            md[#md + 1] = "Marks: "
            md[#md + 1] = ""
        end
    end
    return table.concat(md, "\n") .. "\n"
end

-- ── what a summary keeps ─────────────────────────────────────────────────────

-- The salient tokens of a text: numbers, identifiers with an underscore or a dot, file names, camelCase, ALLCAPS —
-- the very rule the fold review applies, so what is measured here is what the review would check.
local salient, words = require("luamemo.fold").salient, require("luamemo.fold").words

-- The parts of a token, as other spellings of it keep them: cut at "-" and "/", without a version's "v" ("v0.3.0-1" →
-- "0.3.0", "1"; "2026-11-02" → "2026", "11", "02"). An underscore cuts nothing: it is part of a name.
local function parts_of(token)
    local out = {}
    for p in token:lower():gmatch("[^%-/]+") do
        p = p:gsub("^%.+", ""):gsub("%.+$", ""):gsub("^v(%d)", "%1")
        if p ~= "" then out[#out + 1] = p end
    end
    return out
end

local function score(batch, summary)
    local sources, parts = {}, {}
    local total_len = 0
    for _, m in ipairs(batch) do
        local text = (m.title or "") .. " " .. (m.body or "")
        for k in pairs(salient(text)) do sources[k] = true end
        for w in words(text) do for _, p in ipairs(parts_of(w)) do parts[p] = true end end
        total_len = total_len + #(m.body or "")
    end
    local mine = salient((summary.title or "") .. " " .. (summary.body or ""))
    local n_src, kept, n_mine, invented, respelled = 0, 0, 0, 0, 0
    for k in pairs(sources) do n_src = n_src + 1; if mine[k] then kept = kept + 1 end end
    for k in pairs(mine) do
        n_mine = n_mine + 1
        if not sources[k] then
            local known = true
            for _, p in ipairs(parts_of(k)) do known = known and parts[p] end
            if known then respelled = respelled + 1 else invented = invented + 1 end
        end
    end
    -- (per100: facts kept per 100 characters of summary — "coverage" alone rewards length: a summary twice as long
    -- keeps more, and SmolLM2-360M's lead in the spike was mostly that, plan P7)
    local chars = #(summary.title or "") + #(summary.body or "")
    return { coverage = n_src > 0 and kept / n_src or 0, invented = n_mine > 0 and invented / n_mine or 0,
             respelled = n_mine > 0 and respelled / n_mine or 0,
             ratio = total_len > 0 and #(summary.body or "") / total_len or 0,
             per100 = chars > 0 and kept / chars * 100 or 0 }
end

-- (eval/lib.lua's median: the mean of the two middle values for an even count — this bench took the upper one before)
local mean, median = require("eval.lib").mean, require("eval.lib").median

-- Several batches' scores → each one's mean (none of them when no batch has a summary)
local SCORES = { "coverage", "invented", "respelled", "ratio", "per100" }
local function mean_scores(scores)
    local out = {}
    for _, name in ipairs(SCORES) do
        local t = {}
        for i, s in ipairs(scores) do t[i] = s[name] end
        out[name] = mean(t)
    end
    return out
end
local function scores_text(s)
    if not s.coverage then return "no summary to measure" end
    return ("keeps %4.1f %% of the facts (%.2f per 100 characters) · invented %4.1f %%, respelled %4.1f %% · summary %3.0f %% of the source"):format(
        100 * s.coverage, s.per100, 100 * s.invented, 100 * s.respelled, 100 * s.ratio)
end

-- The runs --read wrote under these names → { { name, model, prompt, batches }… }
local function read_runs(names)
    local dir, runs = require("eval.golden").data_dir("summaries"), {}
    for _, name in ipairs(names) do
        local path = dir .. "/" .. name .. ".json"
        local f = io.open(path, "r")
        if not f then die("no " .. path .. " (made by --read " .. name .. " with one --backend)") end
        local run = json.decode(f:read("*a")); f:close()
        if type(run) ~= "table" or type(run.batches) ~= "table" then die(path .. " is not a --read file") end
        run.name = name
        runs[#runs + 1] = run
    end
    return runs, dir
end

-- ── --score: saved runs measured again ───────────────────────────────────────

if args.score then
    for _, run in ipairs(read_runs(args.score)) do
        local scores = {}
        for _, b in ipairs(run.batches) do
            if type(b.summary) == "table" then scores[#scores + 1] = score(b.sources, b.summary) end
        end
        print(("%-28s %s: %d of %d batches with a summary · %s"):format(run.name, tostring(run.model), #scores, #run.batches,
            scores_text(mean_scores(scores))))
    end
    os.exit(0)
end

-- ── --blind: several runs' summaries, shuffled and unnamed, for a person to mark ─────────────────────────────────

if args.blind then
    local lib = require("eval.lib")
    local out_name = table.remove(args.blind, 1)
    local runs, dir = read_runs(args.blind)
    -- (the same batches, or the summaries would be marked against sources they were not made from)
    local function sources_key(b)
        local t = {}
        for _, m in ipairs(b.sources) do t[#t + 1] = (m.title or "") .. "\0" .. (m.body or "") end
        return table.concat(t, "\1")
    end
    local base = runs[1].batches
    for k = 2, #runs do
        local same = #runs[k].batches == #base
        for i = 1, #base do same = same and sources_key(runs[k].batches[i]) == sources_key(base[i]) end
        if not same then die(runs[k].name .. " was not run on the batches of " .. runs[1].name) end
    end
    local rng = lib.rng(4242)
    local key = { runs = {}, batches = {} }
    for _, r in ipairs(runs) do key.runs[#key.runs + 1] = { name = r.name, model = r.model, prompt = r.prompt } end
    -- (no model named and no reason for a missing summary: an error message could say whose it is)
    local md = reading_md("Summaries to read, blind",
        { "Each batch's summaries come in a shuffled order, under letters; no model is named. (plan Phase 4.3)" }, base,
        function(i)
            local out, letters = {}, {}
            for n, r in ipairs(lib.shuffle(runs, rng)) do
                local letter = string.char(64 + n)
                letters[letter] = r.name
                out[n] = { heading = letter, summary = r.batches[i].summary }
            end
            key.batches[i] = letters
            return out
        end)
    assert(util.write_private(dir .. "/" .. out_name .. ".md", md))
    assert(util.write_private(dir .. "/" .. out_name .. ".key.json", json.encode(key) .. "\n"))
    io.stderr:write("reading file: " .. dir .. "/" .. out_name .. ".md (its key: " .. out_name .. ".key.json — not for the reader)\n")
    os.exit(0)
end

-- (the in-process model's own flags: an Ollama run labelled with a prompt it was never sent would mislead the record)
if (args.threads or args.full or args.prompt ~= "json") and args.backend ~= "gguf" then
    usage("--threads, --prompt plain and --full apply to the in-process model only: add --backend gguf")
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

-- ── the backends ─────────────────────────────────────────────────────────────

local common = require("luamemo.summarizers._common")

-- (a summary as luamemo accepts one, _common.summary_of: the prompt's echoed `"..."` placeholders are no summary —
-- they once counted as "parsed")
local function parse_strict(text)
    return (common.summary_of(json.decode(text)))
end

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

-- --prompt plain: the same request with its JSON line replaced, as in the spike's E10, and the answer's first line
-- taken as the title (Markdown heading or bold marks and a "Title:" label dropped); a one-line answer is its own title.
local JSON_LINE = 'Output JSON: { "title": "...", "body": "..." }.\n'
local function plain_prompt(text)
    local a, b = text:find(JSON_LINE, 1, true)
    assert(a, "summarizer_bench: the summary prompt has no JSON line to replace (summarizers/_common changed?)")
    return text:sub(1, a - 1) .. "Write the note as plain text, in at most six sentences.\n" .. text:sub(b + 1)
end
local function parse_plain(text)
    local s = tostring(text or ""):gsub("^%s+", "")
    local first, rest = s:match("^([^\n]*)\n?(.*)$")
    first = first:gsub("^#+%s*", ""):gsub("^%*%*(.-)%*%*$", "%1"):gsub("^[Tt]itle:%s*", "")
    rest = rest:gsub("^%s+", ""):gsub("%s+$", "")
    if rest == "" then rest = first end
    return (common.summary_of({ title = first, body = rest }))
end

-- The model's prompts go in its own chat format, as luamemo's summarizer writes them (luamemo.llm):
-- a bench that wrote its own markers once measured a model fed another model's format (plan W2).
-- --full: the context and the request of summarizers/gguf.lua (gguf.request), not the bench's own.
local llm, gguf = require("luamemo.llm"), require("luamemo.summarizers.gguf")
local gguf_cfg = { gen_model = args.gguf_model, gen_n_ctx = args.full and 4096 or 8192, max_tokens = 700,
                   gguf_threads = args.threads }
local function gguf_request(batch)   -- → the request's text, its answer's token limit
    local text, max_tokens = nil, gguf_cfg.max_tokens
    if args.full then text, max_tokens = gguf.request(batch, gguf_cfg)
    elseif llm.own(gguf_cfg) then text = gguf.request(batch, gguf_cfg)
    else text = common.summary_prompt(batch) end
    if args.prompt == "plain" then text = plain_prompt(text) end
    return text, max_tokens
end

-- The process's memory (Linux /proc/self/status, in MB): peak, resident now, of which file-backed (the mapped
-- weights) and private (the context, buffers, the bench). nil elsewhere.
local function memory_mb()
    local f = io.open("/proc/self/status", "r")
    if not f then return nil end
    local s = {}
    for l in f:lines() do
        local k, v = l:match("^(%a+):%s+(%d+) kB")
        if k then s[k] = tonumber(v) / 1024 end
    end
    f:close()
    return s.VmHWM and { peak = s.VmHWM, rss = s.VmRSS, file = s.RssFile, private = s.RssAnon } or nil
end

backends.gguf = {
    name = "in-process " .. tostring(llm.basename(gguf_cfg)),
    setup = function(be)   -- (the format, once, for the report: what every prompt of the run is written in)
        local prompt, markup, how = llm.prompt("", gguf_cfg)
        if not prompt then die(tostring(markup)) end   -- (luamemo can't write the model's format)
        be.markup, be.markup_from = markup, how
    end,
    run = function(batch)
        local text, max_tokens = gguf_request(batch)
        local t0 = socket.gettime()
        if args.prompt == "plain" then
            local out, err = llm.chat(text, gguf_cfg, { max_tokens = max_tokens })
            local s = out and parse_plain(out)
            return { secs = socket.gettime() - t0, strict = s, lenient = s, raw = out, err = err }
        end
        -- (lenient: read as the summarizer reads it, so "parsed" is what it stores)
        local sum, why, raw = gguf.ask(text, gguf_cfg, { max_tokens = max_tokens })
        return { secs = socket.gettime() - t0, strict = raw and sum and parse_strict(raw), lenient = sum, raw = raw,
                 -- (no summary, and more to say than that the answer held none: the call failed, or the own engine's reason)
                 err = not sum and (not raw or llm.own(gguf_cfg)) and why or nil }
    end,
    memory = memory_mb,
    warm = function()   -- (the model's load is not the cost of a summary)
        local t0 = socket.gettime()
        local ok, err = llm.chat("say ok", gguf_cfg, { max_tokens = 4 })
        if not ok then die(tostring(err)) end
        return socket.gettime() - t0
    end,
}

-- ── run ──────────────────────────────────────────────────────────────────────

local result = { batches = #batches, size = args.size, backends = {} }
for _, key in ipairs(BACKENDS) do
    if args.backend == "both" or args.backend == key then
        local be = backends[key]
        local r = { name = be.name, secs = {}, strict = 0, lenient = 0, scores = {}, errors = 0, outputs = {} }
        if be.setup then be.setup(be) end
        if be.warm then r.load_secs = be.warm() end
        for i, batch in ipairs(batches) do
            local o = be.run(batch)
            r.secs[#r.secs + 1] = o.secs
            if o.err then r.errors = r.errors + 1 end
            if o.strict then r.strict = r.strict + 1 end
            local best = o.strict or o.lenient
            if o.lenient then r.lenient = r.lenient + 1 end
            if best then r.scores[#r.scores + 1] = score(batch, best) end
            r.outputs[i] = { summary = best, raw = o.raw, err = o.err }   -- (for --read; not in --out's JSON)
            io.stderr:write(("  %-34s batch %2d/%d  %6.1f s  %s\n"):format(be.name, i, #batches, o.secs,
                best and "parsed" or ("NOT parsed" .. (o.err and (": " .. tostring(o.err):sub(1, 60)) or ""))))
        end
        r.summary = mean_scores(r.scores)
        r.summary.secs_mean, r.summary.secs_median, r.summary.errors = mean(r.secs), median(r.secs) or 0, r.errors
        r.summary.parsed_strict, r.summary.parsed_lenient = r.strict / #batches, r.lenient / #batches
        r.markup, r.markup_from = be.markup, be.markup_from   -- (the in-process model's chat format, and where it came from)
        r.memory = be.memory and be.memory() or nil
        result.backends[key] = r
        local s, m = r.summary, r.memory
        print(("%-34s %6.1f s/batch (median %.1f)%s%s · parsed %3.0f %% strict, %3.0f %% lenient · %s%s"):format(
            be.name, s.secs_mean, s.secs_median, r.load_secs and (" (load " .. ("%.0f"):format(r.load_secs) .. " s)") or "",
            r.markup and (" · format " .. r.markup .. " (" .. r.markup_from .. ")") or "",
            100 * s.parsed_strict, 100 * s.parsed_lenient, scores_text(s),
            m and (" · peak memory %.0f MB (now %.0f: weights %.0f, private %.0f)"):format(m.peak, m.rss, m.file or 0, m.private or 0) or ""))
    end
end
result.prompt, result.full, result.threads = args.prompt, args.full or false, args.threads

-- The reading file: every batch's sources and what each backend made of them, for a person to mark.
if args.read then
    local G = require("eval.golden")
    local dir = G.data_dir("summaries")
    local ran, shaped = {}, {}
    for _, key in ipairs(BACKENDS) do ran[#ran + 1] = result.backends[key] end
    for i, batch in ipairs(batches) do
        local sources = {}
        for j, m in ipairs(batch) do sources[j] = { title = m.title, body = m.body } end
        shaped[i] = { scope = batch[1].scope, sources = sources }
    end
    local path = dir .. "/" .. args.read .. ".md"
    assert(util.write_private(path, reading_md("Summaries to read", { "(plan Phase 3.3)" }, shaped, function(i)
        local out = {}
        for _, r in ipairs(ran) do
            local o = r.outputs[i]
            out[#out + 1] = { heading = "— " .. r.name, summary = o.summary, note = tostring(o.err or "the answer held none") }
        end
        return out
    end)))
    io.stderr:write("reading file: " .. path .. "\n")
    -- For --blind: one backend's summaries with their sources. A run of both has two, so it writes none — and removes
    -- an older NAME.json, which --blind would otherwise take for this run's.
    local spath = dir .. "/" .. args.read .. ".json"
    if #ran == 1 then
        local r = ran[1]
        local side = { model = r.name, prompt = args.prompt, full = args.full or false, threads = args.threads, batches = {} }
        for i, b in ipairs(shaped) do
            -- (raw: the model's whole answer — what a repeated run compares, and why a batch did not parse)
            side.batches[i] = { scope = b.scope, sources = b.sources, summary = r.outputs[i].summary,
                                raw = r.outputs[i].raw, err = r.outputs[i].err and tostring(r.outputs[i].err) or nil }
        end
        assert(util.write_private(spath, json.encode(side) .. "\n"))
        io.stderr:write("for --blind: " .. spath .. "\n")
    else
        if util.exists(spath) then assert(os.remove(spath)) end
        io.stderr:write("no " .. args.read .. ".json for --blind: that takes a run of one --backend\n")
    end
end
for _, r in pairs(result.backends) do r.outputs = nil end   -- (real text stays out of --out's JSON)

if args.out then
    local f = assert(io.open(args.out, "w"))
    f:write(json.encode(result)); f:close()
end
