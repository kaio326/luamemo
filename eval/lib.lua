-- eval/lib.lua — small helpers the eval runners and tools share, so each has one definition (development only; part
-- of the eval kit that `memo eval` installs, since kit runners use it).
--
--   local lib = require("eval.lib")
--   lib.rng(seed)          → next(n): a seeded integer in 1..n (Lehmer / MINSTD; no shared math.random state)
--   lib.uniform(seed)      → next(): a seeded number in (0, 1), the same sequence
--   lib.shuffle(list, rng) → a new list, Fisher–Yates with that source
--   lib.read_jsonl(path, opts) → rows (JSON Lines); opts.missing_ok: a missing file is {} instead of an error
--   lib.mean(values)       → the arithmetic mean; nil for none
--   lib.median(values)     → the median (the mean of the two middle values for an even count); nil for none
--   lib.screen(text)       → text safe to print on a terminal: control characters (escape sequences) become "?",
--                            line breaks and tabs kept
--   lib.embedder_setup(name, setup) → setup | nil, why: a benchmark runner's --embedder as luamemo settings put into
--                            `setup`, from the environment — hash (384); static: MEMO_STATIC_MODEL (default the listed
--                            one), at its model's dimension; gguf: MEMO_GGUF_MODEL, MEMO_GGUF_DIM; ollama / tei /
--                            openai: <NAME>_URL, _MODEL, _DIM (openai: OPENAI_API_KEY; tei: EMBED_TIMEOUT_MS)
--   lib.blend_setup(setup, v) → setup | nil, why: a runner's --weights V — the search blend vector V, fts 1 − V
--                            (MEMO_HYBRID_WEIGHTS), put into `setup`
--   lib.runner_setup(setup, args) → setup: every runner's setup from its arguments (--embedder, EMBED_PROMPTS,
--                            --summarizer-model, --weights); a refused value exits 2 with the reason
--   lib.usage_exit(why)    → the reason on stderr, exit 2
--   lib.parse_spec(spec)   → { kind, … } | nil, why: an embedder SPEC (golden_run rank, sentiment_head)
--   lib.spec_setup(parsed, setup) → setup | nil, why: a parsed SPEC's embedder, as a project runs it
--
-- "The same seed gives the same result" across runners depends on these being bit-identical: change them only with
-- every runner's results in mind.

local json = require("luamemo.json")

local M = {}

-- (the generator is luamemo.util's, the one product code trains with: MINSTD, 2^31 - 1)
local lehmer, P = require("luamemo.util").lehmer, require("luamemo.util").LEHMER_MODULUS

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

function M.mean(values)
    if #values == 0 then return nil end
    local sum = 0
    for _, v in ipairs(values) do sum = sum + v end
    return sum / #values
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

--- Nearest-rank percentile (p in 0..100) of a list of numbers, left unchanged → number | nil (an empty list)
function M.percentile(values, p)
    local n = #values
    if n == 0 then return nil end
    local s = {}
    for i = 1, n do s[i] = values[i] end
    table.sort(s)
    return s[math.max(1, math.ceil(p / 100 * n))]
end

function M.screen(text)
    return (tostring(text or ""):gsub("[%z\1-\8\11-\31\127]", "?"):gsub("\194[\128-\159]", "?"))
end

local function env(name)
    local v = os.getenv(name)
    return v ~= "" and v or nil
end

function M.blend_setup(setup, value)
    local v = tonumber(value)
    if not v or v < 0 or v > 1 then return nil, "--weights takes the vector share, a number from 0 to 1 (fts gets the rest)" end
    setup.hybrid_weights = { vector = v, fts = 1 - v }
    return setup
end

-- luamemo's static embedder running `model` (a listed name, installed by memo model install, or a Model2Vec folder's
-- path) at its own dimension, into setup → setup | nil, label .. the reason it doesn't load.
local function static_setup(setup, model, label)
    setup.embedder_local, setup.static_model = "static", model
    local dim, why = require("luamemo.embedders.static").dim(setup)
    if not dim then return nil, label .. tostring(why) end
    setup.embed_dim = dim
    return setup
end

function M.embedder_setup(name, setup)
    if name == "hash" then
        setup.embedder_local, setup.embed_dim = "hash", 384
    elseif name == "static" then
        -- (MEMO_STATIC_MODEL; unset, refused — the static embedder has no default model)
        return static_setup(setup, require("luamemo.settings").static_model({}), "--embedder static: ")
    elseif name == "gguf" then
        -- In-process GGUF embedder (EmbeddingGemma via LuaJIT FFI). Raw text (no task prompts) for a fair comparison.
        setup.embedder_local = "gguf_ffi"
        setup.embedder_model = env("MEMO_GGUF_MODEL") or ((os.getenv("HOME") or "") .. "/models/embeddinggemma-300M-Q8_0.gguf")
        setup.embed_dim = tonumber(env("MEMO_GGUF_DIM") or "768")
    elseif name == "ollama" then
        setup.embedder_adapter = "ollama"
        setup.embedder_url = env("OLLAMA_URL") or "http://127.0.0.1:11434/api/embeddings"
        setup.embedder_model = env("OLLAMA_MODEL") or "nomic-embed-text"
        setup.embed_dim = tonumber(env("OLLAMA_DIM") or "768")
    elseif name == "tei" then
        -- Hugging Face text-embeddings-inference: used for bge-m3, whose Ollama path returns NaN on inputs over about
        -- 600 characters (upstream bug; eval/sidecars/tei.md). CPU TEI can take 30–90 s per request.
        setup.embedder_adapter = "tei"
        setup.embedder_url = env("TEI_URL") or "http://127.0.0.1:8081/embed"
        setup.embedder_model = env("TEI_MODEL") or "BAAI/bge-m3"
        setup.embed_dim = tonumber(env("TEI_DIM") or "1024")
        setup.embed_timeout_ms = tonumber(env("EMBED_TIMEOUT_MS") or "120000")
    elseif name == "openai" then
        local key = env("OPENAI_API_KEY")
        if not key then return nil, "OPENAI_API_KEY required for --embedder openai" end
        setup.embedder_adapter = "openai"
        setup.embedder_url = env("OPENAI_URL") or "https://api.openai.com/v1/embeddings"
        setup.embedder_model = env("OPENAI_MODEL") or "text-embedding-3-small"
        setup.embedder_headers = { Authorization = "Bearer " .. key }
        setup.embed_dim = tonumber(env("OPENAI_DIM") or "1536")
    else
        return nil, "unknown --embedder: " .. tostring(name) .. " (hash, static, gguf, ollama, tei, openai)"
    end
    return setup
end

--- An embedder named by a SPEC (golden_run rank, sentiment_head embed / owner) → { kind, … } | nil, why:
---   hash · gguf:PATH:DIM[:auto|none] · static:DIR[:nocap] (DIR: a listed name or a Model2Vec folder; nocap: every
---   token) · spike:static:DIR · spike:bert:DIR[:chunk] (golden_run's spike models). For static, a trailing ":word"
---   other than nocap is part of the folder's path; gguf and spike refuse any flag but their own.
function M.parse_spec(spec)
    spec = tostring(spec)
    if spec == "hash" then return { kind = "hash" } end
    local kind, rest = spec:match("^(%a+):(.+)$")
    if kind == "gguf" then
        local path, dim, prompts = rest:match("^(.-):(%d+):?(%a*)$")
        if not path or path == "" then return nil, "gguf spec wants gguf:PATH:DIM[:auto|none], got " .. spec end
        if prompts ~= "" and prompts ~= "auto" and prompts ~= "none" then return nil, "prompts must be auto or none" end
        return { kind = "gguf", path = path, dim = tonumber(dim), prompts = prompts ~= "" and prompts or "none" }
    elseif kind == "static" then
        local dir, flag = rest:match("^(.*):(%a+)$")
        if not dir or flag ~= "nocap" then dir, flag = rest, "" end
        if dir == "" then return nil, "static spec wants static:DIR[:nocap]" end
        return { kind = "static", dir = dir, nocap = flag == "nocap" }
    elseif kind == "spike" then
        local sub, remainder = rest:match("^(%a+):(.+)$")
        if sub ~= "static" and sub ~= "bert" then return nil, "spike spec wants spike:static:DIR or spike:bert:DIR[:chunk]" end
        local dir, flag = remainder:match("^(.*):(%a+)$")
        if not dir then dir, flag = remainder, "" end
        if flag ~= "" and flag ~= "chunk" then return nil, "the only flag of a spike spec is chunk" end
        if dir == "" then return nil, "spike spec wants a model directory" end
        return { kind = "spike", model = sub, dir = dir, chunk = flag == "chunk" }
    end
    return nil, "unknown embedder spec: " .. spec
end

--- A parsed SPEC's embedder, as a project runs it (hash, gguf, static with its token cut), into setup → setup |
--- nil, why. static:DIR:nocap and the spike models are no setting: golden_run puts them in place itself.
function M.spec_setup(parsed, setup)
    if parsed.kind == "hash" then return M.embedder_setup("hash", setup)
    elseif parsed.kind == "gguf" then
        setup.embedder_local, setup.embedder_model, setup.embed_dim = "gguf_ffi", parsed.path, parsed.dim
        setup.embed_prompts = parsed.prompts
    elseif parsed.kind == "static" and not parsed.nocap then
        return static_setup(setup, parsed.dir, "the static model doesn't load: ")
    else
        return nil, "not an embedder luamemo runs as it is (hash, gguf:PATH:DIM[:prompts], static:DIR): "
            .. (parsed.kind == "static" and "static:…:nocap" or tostring(parsed.kind))
    end
    return setup
end

--- A runner's usage error: the reason on stderr, exit 2 (a refused --embedder never falls back to another one).
function M.usage_exit(why)
    io.stderr:write(tostring(why), "\n")
    os.exit(2)
end

--- Every runner's setup from its arguments → setup (exits 2 with the reason on a refused value): --embedder
--- (embedder_setup), EMBED_PROMPTS (none | auto | JSON, luamemo.embed), --summarizer-model (Ollama, for
--- consolidation's synthesis; OLLAMA_SUMMARIZER_URL) and --weights (blend_setup).
function M.runner_setup(setup, args)
    local ok, why = M.embedder_setup(args.embedder, setup)
    if not ok then return M.usage_exit(why) end
    setup.embed_prompts = env("EMBED_PROMPTS")
    if args.summarizer_model then
        setup.summarizer_adapter = "ollama"
        setup.summarizer_url = env("OLLAMA_SUMMARIZER_URL") or "http://127.0.0.1:11434/api/generate"
        setup.summarizer_model = args.summarizer_model
    end
    if args.weights then
        ok, why = M.blend_setup(setup, args.weights)
        if not ok then return M.usage_exit(why) end
    end
    return setup
end

return M
