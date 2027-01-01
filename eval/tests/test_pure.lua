-- eval/tests/test_pure.lua
-- Merged pure-Lua tests (no DB, no network):
--   Recommend       (cli.recommend decision tree)
--   Paraphrase      (eval/utils.lua deterministic generator)
--   Cross Encoder   (rerankers.cross_encoder with a stand-in luamemo.http)
--   Index format numbers, shared helpers (util / federation.common)
--
-- Usage:
--   luajit eval/tests/run.lua --only pure

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
require("eval.tests._isolated")   -- (only through eval/tests/run.lua: never the real settings or data)

local pass = 0
local fail = 0

local function check(label, ok, detail)
    if ok then
        io.write("[PASS] " .. label .. "\n")
        pass = pass + 1
    else
        io.write("[FAIL] " .. label .. (detail and (" — " .. detail) or "") .. "\n")
        fail = fail + 1
    end
end

local function header(s)
    io.write(string.format("\n=== %s ===\n", s))
end

-- =========================================================================
-- Recommend
-- =========================================================================
header("Recommend")

do
    local R = require("luamemo.cli.recommend")

    -- Services as calibrate's probes report them once they answered a real
    -- embedding from this host (probe.ollama_ready / probe.tei_ready).
    local OLL = { url = "http://localhost:11434/api/embeddings", model = "nomic-embed-text", dim = 768 }
    local TEI = { url = "http://127.0.0.1:8081/embed", model = "BAAI/bge-m3", dim = 1024,
                  container = "lapis-tei-embed" }

    local cases = {
        -- In-process GGUF is the preferred default once it is actually set up
        -- (shim built + model present + selftest passed) — never before.
        { "GGUF ready -> in-process GGUF (preferred default)",
          { gguf_capable=true, gguf_ready=true, gguf_model="/m/embeddinggemma-300M-Q8_0.gguf" },
          "gguf", "embeddinggemma-300M-Q8_0.gguf" },
        { "GGUF ready preempts the GPU+Docker service ladder",
          { gguf_capable=true, gguf_ready=true, gguf_model="/m/embeddinggemma-300M-Q8_0.gguf",
            has_gpu=true, gpu_free_mb=8192, has_docker=true },
          "gguf", "embeddinggemma-300M-Q8_0.gguf" },
        { "GGUF-capable but not set up, nothing else -> interim hash (not a broken gguf_ffi)",
          { gguf_capable=true },
          "hash", "hash" },
        { "GGUF-capable but not set up, Ollama serving -> ollama now",
          { gguf_capable=true, ollama_ready=OLL },
          "ollama", "nomic-embed-text" },
        { "gguf_ready without a model path is not ready",
          { gguf_capable=true, gguf_ready=true },
          "hash", "hash" },
        { "GGUF opted out (--no-gguf) -> falls back to a serving service",
          { gguf_capable=true, allow_gguf=false, ollama_ready=OLL },
          "ollama", "nomic-embed-text" },
        -- Service ladder: only services that answered a real embedding count.
        { "Ollama serving -> ollama",
          { has_gpu=true, gpu_free_mb=4096, has_docker=true, has_ollama=true, ollama_ready=OLL },
          "ollama", "nomic-embed-text" },
        { "TEI + Ollama serving, multilingual -> tei",
          { tei_ready=TEI, ollama_ready=OLL, multilingual=true },
          "tei", "BAAI/bge-m3" },
        { "TEI serving, long rows -> tei",
          { tei_ready=TEI, long_rows=true },
          "tei", "BAAI/bge-m3" },
        { "TEI + Ollama serving, English short -> ollama (lighter)",
          { tei_ready=TEI, ollama_ready=OLL },
          "ollama", "nomic-embed-text" },
        { "Only TEI serving, English short -> tei",
          { tei_ready=TEI },
          "tei", "BAAI/bge-m3" },
        { "GPU below 2GB free, Ollama serving -> ollama",
          { has_gpu=true, gpu_free_mb=512, ollama_ready=OLL },
          "ollama", "nomic-embed-text" },
        { "GPU+Docker but nothing serving -> nil (no unverified service URL)",
          { has_gpu=true, gpu_free_mb=8192, has_docker=true, ram_mb=8192, multilingual=true },
          nil, nil },
        { "Ollama reachable but model not pulled -> nil",
          { has_docker=true, ram_mb=8192, has_ollama=true, ollama_not_ready="model not found" },
          nil, nil },
        { "No local embedder at all -> nil (no hosted API is ever recommended)",
          {},
          nil, nil },
        { "Nothing, allow_hash -> hash",
          { allow_hash=true },
          "hash", "hash" },
    }

    for _, c in ipairs(cases) do
        local name, profile, want_a, want_m = c[1], c[2], c[3], c[4]
        local rec, err = R.decide(profile)
        if want_a == nil then
            check("recommend: " .. name, rec == nil,
                rec and ("unexpectedly got " .. (rec.adapter or "?")) or nil)
        elseif not rec then
            check("recommend: " .. name, false, "nil (err=" .. tostring(err) .. ")")
        elseif rec.adapter ~= want_a or rec.model ~= want_m then
            check("recommend: " .. name, false,
                string.format("got %s/%s want %s/%s", rec.adapter, rec.model, want_a, want_m))
        else
            check("recommend: " .. name, true)
        end
    end

    -- Field-level checks for the gguf branches (what calibrate persists).
    do
        local model = "/m/embeddinggemma-300M-Q8_0.gguf"
        local r = R.decide({ gguf_capable=true, gguf_ready=true, gguf_model=model, gguf_dim=768 })
        check("recommend: gguf ready persists the model path",
            r and r.setup_keys.embedder_model == model and r.setup_keys.embedder_local == "gguf_ffi")
        check("recommend: gguf ready uses the model's native dim",
            r and r.dim == 768 and r.setup_keys.embed_dim == 768)
        check("recommend: gguf ready -> no upgrade guide", r and not r.gguf_upgrade)

        local r2 = R.decide({ gguf_capable=true, gguf_ready=true, gguf_model=model, gguf_dim=512 })
        check("recommend: non-768 gguf model -> its own dim", r2 and r2.setup_keys.embed_dim == 512)

        -- EmbeddingGemma 2: its 8K context (24,000 characters) and task prompts; the 300M model as before.
        local eg2 = "/m/embeddinggemma-2-Q8_0.gguf"
        local r3 = R.decide({ gguf_capable=true, gguf_ready=true, gguf_model=eg2, gguf_dim=768 })
        check("recommend: EmbeddingGemma 2 -> 24,000-character cap and task prompts (auto)",
            r3 and r3.setup_keys.embed_max_chars == 24000 and r3.setup_keys.embed_prompts == "auto")
        check("recommend: the 300M model -> 8,000 characters, no prompts (as before)",
            r.setup_keys.embed_max_chars == 8000 and r.setup_keys.embed_prompts == nil)
        local probe = require("luamemo.cli.probe")
        check("probe: the default model is EmbeddingGemma 2, the 300M one is still looked for",
            probe.GGUF_DEFAULT_MODEL == "embeddinggemma-2-Q8_0.gguf"
            and probe.GGUF_PREVIOUS_MODELS[1] == "embeddinggemma-300M-Q8_0.gguf"
            and probe.GGUF_DEFAULT_URL:find("embeddinggemma-2-GGUF", 1, true) ~= nil)

        local h = R.decide({ gguf_capable=true, gguf_not_ready="native shim not built" })
        check("recommend: interim hash runs at the gguf dim (768)",
            h and h.dim == 768 and h.setup_keys.embed_dim == 768)
        check("recommend: interim pick flags the upgrade guide", h and h.gguf_upgrade == true)
        check("recommend: not-ready reason is in the rationale",
            h and table.concat(h.rationale, " "):find("native shim not built", 1, true) ~= nil)

        local o = R.decide({ gguf_capable=true, ollama_ready=OLL })
        check("recommend: service-ladder interim also flags the upgrade", o and o.gguf_upgrade == true)

        local no = R.decide({ gguf_capable=true, allow_gguf=false, allow_hash=true })
        check("recommend: --no-gguf -> no upgrade guide, hash at 384",
            no and not no.gguf_upgrade and no.dim == 384)

        local plain = R.decide({ allow_hash=true })
        check("recommend: --allow-hash on a non-gguf host -> hash at 384", plain and plain.dim == 384)
    end

    -- Field-level checks for the service branches: the persisted URL is the
    -- host-side endpoint that was tested (with its API path).
    do
        local o = R.decide({ ollama_ready = OLL })
        check("recommend: ollama persists the tested host endpoint",
            o and o.setup_keys.embedder_url == OLL.url and o.setup_keys.embedder_adapter == "ollama")
        check("recommend: ollama dim comes from the live probe", o and o.setup_keys.embed_dim == 768)

        local t = R.decide({ tei_ready = TEI, multilingual = true })
        check("recommend: tei persists the tested host endpoint",
            t and t.setup_keys.embedder_url == TEI.url and t.setup_keys.embedder_adapter == "tei")
        check("recommend: tei dim comes from the live probe", t and t.setup_keys.embed_dim == 1024)
        check("recommend: tei safe chars keyed by model basename (bge-m3)",
            t and t.setup_keys.embed_max_chars == R.SAFE_CHARS["bge-m3"])

        local unknown = R.decide({ tei_ready = { url = "http://127.0.0.1:9000/embed",
            model = "acme/mystery-embed", dim = 512, container = "x" } })
        check("recommend: unknown service model -> conservative 6000 chars",
            unknown and unknown.setup_keys.embed_max_chars == 6000 and unknown.setup_keys.embed_dim == 512)

        local leaked = {}
        for _, p in ipairs({ { ollama_ready = OLL }, { tei_ready = TEI }, { tei_ready = TEI, long_rows = true },
                             { gguf_capable = true, ollama_ready = OLL } }) do
            local r = R.decide(p)
            local u = r and r.setup_keys.embedder_url or ""
            if u:find("host.docker.internal", 1, true) or u:find("lapis-tei-embed", 1, true) then
                leaked[#leaked + 1] = u
            end
        end
        check("recommend: persisted URL is never a container-only hostname", #leaked == 0,
            table.concat(leaked, ", "))

        local _, why = R.decide({ has_gpu=true, gpu_free_mb=8192, has_docker=true, ram_mb=8192, multilingual=true })
        check("recommend: nothing serving -> hint to start TEI bge-m3 (GPU image)",
            why and why:find("docker run", 1, true) and why:find("--gpus all", 1, true)
                and why:find("--model-id BAAI/bge-m3", 1, true) ~= nil, why)

        local _, why2 = R.decide({ has_ollama=true, ollama_not_ready="model 'nomic-embed-text' not found" })
        check("recommend: Ollama not-ready reason surfaces", why2 and why2:find("not found", 1, true) ~= nil, why2)
    end

    -- The static embedder (plan Phase 5.4): below a set-up GGUF model and a running service, above hash; its model
    -- recorded by name; offered (never installed here) when hash would be the pick.
    do
        local ST = { name = "potion-base-8M", dim = 256 }
        local OFFER = { name = "potion-base-8M", size_text = "29.5 MB" }
        local s = R.decide({ static_ready = ST })
        check("recommend: static installed -> static, its model recorded by name, at its dim",
            s and s.adapter == "static" and s.setup_keys.embedder_local == "static"
            and s.setup_keys.static_model == "potion-base-8M" and s.setup_keys.embed_dim == 256 and not s.static_offer)
        local sg = R.decide({ static_ready = ST, gguf_capable = true, gguf_not_ready = "no model" })
        check("recommend: static is the interim pick on a GGUF-capable host (not hash), the upgrade still offered",
            sg and sg.adapter == "static" and sg.gguf_upgrade == true)
        local g = R.decide({ static_ready = ST, gguf_capable = true, gguf_ready = true,
            gguf_model = "/m/embeddinggemma-2-Q8_0.gguf", gguf_dim = 768 })
        check("recommend: a set-up GGUF model wins over static", g and g.setup_keys.embedder_local == "gguf_ffi")
        local o = R.decide({ static_ready = ST, ollama_ready = OLL })
        check("recommend: a running embedding service wins over static", o and o.setup_keys.embedder_adapter == "ollama")
        local h = R.decide({ allow_hash = true, static_offer = OFFER })
        check("recommend: hash with a static model to install -> offered, with its size, in the rationale",
            h and h.adapter == "hash" and h.static_offer and h.static_offer.name == "potion-base-8M"
            and h.static_offer.size_text == "29.5 MB"
            and table.concat(h.rationale, " "):find("memo model install potion-base-8M (29.5 MB", 1, true) ~= nil)
        local hi = R.decide({ gguf_capable = true, gguf_not_ready = "no model", static_offer = OFFER })
        check("recommend: the interim hash pick offers it too", hi and hi.adapter == "hash" and hi.static_offer
            and hi.static_offer.name == "potion-base-8M")
        local so = R.decide({ ollama_ready = OLL, static_offer = OFFER })
        check("recommend: no offer when the pick is not hash", so and so.static_offer == nil)
        local _, why = R.decide({ static_offer = OFFER })
        check("recommend: no embedder at all -> the static model is the first option named",
            why and why:find("Options: memo model install potion-base-8M", 1, true) ~= nil, why)
        -- what calibrate hands the wrapper (--write): the settings, the static model by name; the offer when made
        local C = require("luamemo.cli.calibrate")
        local lines = table.concat(C.write_lines(s), "\n")
        check("calibrate --write: MEMO_EMBEDDER=static, MEMO_STATIC_MODEL by name, MEMO_EMBED_DIM=256, no offer",
            lines:find("MEMO_EMBEDDER='static'", 1, true) and lines:find("MEMO_STATIC_MODEL='potion-base-8M'", 1, true)
            and lines:find("MEMO_EMBED_DIM='256'", 1, true) and not lines:find("OFFER", 1, true), lines)
        lines = table.concat(C.write_lines(h), "\n")
        check("calibrate --write: hash, and the offer with its size (not a setting)",
            lines:find("MEMO_EMBEDDER='hash'", 1, true) and lines:find("MEMO_OFFER_STATIC_MODEL='potion-base-8M'", 1, true)
            and lines:find("MEMO_OFFER_STATIC_SIZE='29.5 MB'", 1, true) and not lines:find("MEMO_STATIC_MODEL", 1, true), lines)
    end

    -- probe.parse_docker_port: host address of a TEI container's published port.
    do
        local P = require("luamemo.cli.probe")
        for _, c in ipairs({
            { "127.0.0.1:8081->80/tcp",                     "127.0.0.1:8081" },
            { "0.0.0.0:8081->80/tcp, [::]:8081->80/tcp",    "127.0.0.1:8081" },
            { "192.168.1.5:9000->80/tcp",                   "192.168.1.5:9000" },
            { "80/tcp",                                     nil },
            { "0.0.0.0:5433->5432/tcp",                     nil },
            { "",                                           nil },
        }) do
            local got = P.parse_docker_port(c[1], 80)
            check(("probe.parse_docker_port(%q) = %s"):format(c[1], tostring(c[2])), got == c[2],
                "got " .. tostring(got))
        end
    end

    local rec, err = R.decide({})
    check("recommend: empty profile -> nil", rec == nil,
        rec and "unexpectedly got " .. (rec.adapter or "?") or nil)
    io.write("  empty profile -> nil (" .. (err or ""):gsub("\n.*", "") .. "...)\n")

    check("SAFE_CHARS[bge-m3] == 24000",       R.SAFE_CHARS["bge-m3"] == 24000)
    check("SAFE_CHARS[nomic-embed-text] == 6000", R.SAFE_CHARS["nomic-embed-text"] == 6000)
end

-- =========================================================================
-- Paraphrase
-- =========================================================================
header("Paraphrase")

do
    local pp = require("utils")

    local cases = {
        "Did I buy the car at the big dealership?",
        "What movie did you like best in 2024?",
        "I went to the doctor on Monday.",
        "My company is in Toronto.",
        "Sphinx of black quartz, judge my vow.",
    }

    for _, q in ipairs(cases) do
        local v = pp.variants(q, 3)
        -- Determinism
        local v2 = pp.variants(q, 3)
        for i = 1, 3 do
            check("paraphrase determinism v" .. i .. " for: " .. q:sub(1, 30),
                v[i] == v2[i], "non-determinism")
        end
        -- Each variant differs from original
        for i = 1, 3 do
            check("paraphrase variant " .. i .. " differs from input",
                v[i] ~= q, "variant " .. i .. " unchanged")
        end
    end

    local v6 = pp.variants("Did I buy the big car?", 6)
    check("paraphrase n=6 produces 6 variants", #v6 == 6, "got " .. #v6)
end

-- =========================================================================
-- Cross Encoder
-- =========================================================================
header("Cross Encoder")

do
    local json = require("luamemo.json")

    -- A stand-in luamemo.http, injected BEFORE (re)loading the adapter (it
    -- captures the module at load time); the real one is restored at the end.
    local fake_response
    local real_http = package.loaded["luamemo.http"]
    package.loaded["luamemo.http"] = {
        request = function() return fake_response.status, fake_response.body, nil end,
    }
    package.loaded["luamemo.rerankers.cross_encoder"] = nil

    local ce = require("luamemo.rerankers.cross_encoder")

    local hits = {
        { id = 1, title = "alpha", body = "first candidate body" },
        { id = 2, title = "beta",  body = "second candidate body" },
        { id = 3, title = "gamma", body = "third candidate body" },
    }

    -- Test 1: TEI native shape
    fake_response = {
        status = 200,
        body = json.encode({
            { index = 2, score = 0.91 },
            { index = 0, score = 0.62 },
            { index = 1, score = 0.05 },
        }),
    }
    local out, err = ce.rerank("q", hits, { rerank_url = "http://x/rerank" })
    check("cross_encoder TEI: no error",       err == nil, tostring(err))
    check("cross_encoder TEI: result count=3", out ~= nil and #out == 3,
        tostring(out and #out))
    check("cross_encoder TEI: its text 2, counted from 0, is hit 3",  out ~= nil and out[1] ~= nil and out[1].index == 3,
        tostring(out and out[1] and out[1].index))
    check("cross_encoder TEI: row1.score≈0.91",
        out ~= nil and out[1] ~= nil and math.abs(out[1].score - 0.91) < 1e-6,
        tostring(out and out[1] and out[1].score))
    check("cross_encoder TEI: … and its text 0 is hit 1",  out ~= nil and out[2] ~= nil and out[2].index == 1,
        tostring(out and out[2] and out[2].index))

    -- Test 2: Cohere/Jina shape
    fake_response = {
        status = 200,
        body = json.encode({
            results = {
                { index = 1, relevance_score = 0.88 },
                { index = 2, relevance_score = 0.40 },
            },
        }),
    }
    out, err = ce.rerank("q", hits, { rerank_url = "http://x/rerank" })
    check("cross_encoder Cohere: no error",        err == nil, tostring(err))
    check("cross_encoder Cohere: result count=2",  out ~= nil and #out == 2,
        tostring(out and #out))
    check("cross_encoder Cohere: its text 1 is hit 2",    out ~= nil and out[1] ~= nil and out[1].index == 2,
        tostring(out and out[1] and out[1].index))
    check("cross_encoder Cohere: row1.score≈0.88",
        out ~= nil and out[1] ~= nil and math.abs(out[1].score - 0.88) < 1e-6,
        tostring(out and out[1] and out[1].score))

    -- Test 3: missing rerank_url
    out, err = ce.rerank("q", hits, {})
    check("cross_encoder missing url: out=nil", out == nil)
    check("cross_encoder missing url: error msg", err ~= nil and err:find("rerank_url not set") ~= nil,
        tostring(err))

    -- Test 4: HTTP 503
    fake_response = { status = 503, body = "Service Unavailable" }
    out, err = ce.rerank("q", hits, { rerank_url = "http://x/rerank" })
    check("cross_encoder HTTP 503: out=nil", out == nil)
    check("cross_encoder HTTP 503: error mentions HTTP 503",
        err ~= nil and err:find("HTTP 503") ~= nil, tostring(err))

    -- Test 5: malformed JSON
    fake_response = { status = 200, body = "not json at all" }
    out, err = ce.rerank("q", hits, { rerank_url = "http://x/rerank" })
    check("cross_encoder bad JSON: out=nil",  out == nil)
    check("cross_encoder bad JSON: err set",  err ~= nil)

    -- Test 6: empty hits
    out, err = ce.rerank("q", {}, { rerank_url = "http://x/rerank" })
    check("cross_encoder empty hits: no error", err == nil, tostring(err))
    check("cross_encoder empty hits: out empty", out ~= nil and #out == 0,
        tostring(out and #out))
    package.loaded["luamemo.http"] = real_http
    package.loaded["luamemo.rerankers.cross_encoder"] = nil
end

-- =========================================================================
-- The Ollama reranker and the rerank stats (what the benchmarks report as its cost)
-- =========================================================================
header("Ollama reranker")

do
    local json = require("luamemo.json")
    local sent, reply
    local real_http = package.loaded["luamemo.http"]
    package.loaded["luamemo.http"] = {
        request = function(_, o) sent = json.decode(o.body); return 200, reply, nil end,
    }
    package.loaded["luamemo.rerankers.ollama"] = nil
    local rerank = require("luamemo.rerank")
    rerank.stats(true)
    local hits = { { id = 1, title = "a", body = "deploys go through staging" }, { id = 2, title = "b", body = "lunch" } }
    reply = json.encode({ response = json.encode({ scores = { { index = 2, score = 0.9 }, { index = 1, score = 0.1 } } }),
        prompt_eval_count = 100, eval_count = 20 })
    local out = rerank.rerank("where do deploys go", hits, { rerank_adapter = "ollama",
        rerank_url = "http://x/api/generate", rerank_model = "gemma4:e4b" })
    check("ollama: the request asks for JSON without thinking (think = false), the model named",
        sent and sent.think == false and sent.format == "json" and sent.model == "gemma4:e4b", json.encode(sent))
    check("ollama: the scores reorder the hits", out and out[1].id == 2 and out[2].id == 1)
    reply = json.encode({ response = "not json", prompt_eval_count = 50, eval_count = 5 })
    local kept = rerank.rerank("q", hits, { rerank_adapter = "ollama", rerank_url = "http://x/api/generate" })
    check("ollama: a reply that isn't the JSON fails the rerank (nil)", kept == nil)
    local s = rerank.stats()
    check("rerank stats: both calls timed, the model's tokens counted (prompt + generated), one failed",
        #s.ms == 2 and s.tokens[1] == 120 and s.tokens[2] == 55 and s.failed == 1, json.encode(s))
    package.loaded["eval.metrics"] = nil
    local rs = require("eval.metrics").rerank_summary()
    check("metrics.rerank_summary: ms mean / p90, tokens mean, failures",
        rs.rerank_ms_mean and rs.rerank_ms_p90 and rs.rerank_tokens_mean == 87.5 and rs.rerank_failed == 1,
        json.encode(rs))
    rerank.stats(true)
    check("metrics.rerank_summary: nothing reranked → {}", next(require("eval.metrics").rerank_summary()) == nil)
    package.loaded["luamemo.http"] = real_http
    package.loaded["luamemo.rerankers.ollama"] = nil
end

-- =========================================================================
-- A null where a server's answer should have something: a bad answer with a reason, no error raised past the caller
-- =========================================================================
header("Null answers")

do
    local H, json = require("eval.tests._harness"), require("luamemo.json")
    local NULLS = { "null", '{"data":null}', '{"data":[null]}', '{"embeddings":null}', '{"embedding":null}', '{"vector":null}',
                    '{"choices":null}', '{"choices":[null]}', '{"choices":[{"message":null}]}', '{"response":null}', "[null]" }
    local wrong, answers
    local function asked(name, fn, ...)
        local ok, got, why = pcall(fn, ...)
        if not ok or got ~= nil or type(why) ~= "string" then
            wrong = wrong or ("%s: %s → %s"):format(name, answers, tostring(ok and got or got))
        end
    end
    local modules, http = {}, { request = function() return 200, answers, nil end }
    -- (rerankers through luamemo.rerank, which looks at what the adapter gives; its copy here loads its adapters anew)
    for _, name in ipairs({ "summarizers.openai", "summarizers.ollama", "rerankers.openai", "rerankers.ollama",
                            "rerankers.cross_encoder", "rerank", "embed" }) do
        local before = package.loaded["luamemo." .. name]
        package.loaded["luamemo." .. name] = nil
        H.with(package.loaded, "luamemo.http", http, function() modules[name] = require("luamemo." .. name) end)
        package.loaded["luamemo." .. name] = before
    end
    local notes = { { id = 1, title = "a", body = "one" } }
    local function reranked(adapter)
        return H.with(package.loaded, "luamemo.rerankers." .. adapter, modules["rerankers." .. adapter], function()
            return modules.rerank.rerank("q", notes, { rerank_adapter = adapter, rerank_url = "http://x/api" })
        end)
    end
    for _, text in ipairs(NULLS) do
        answers = text
        for _, name in ipairs({ "openai_compatible", "voyage", "cohere", "generic", "ollama", "tei", "deepseek", "anthropic" }) do
            asked(name, require("luamemo.adapters." .. name).parse_response, json.decode(text), {})
        end
        for _, name in ipairs({ "summarizers.openai", "summarizers.ollama" }) do
            asked(name, modules[name].summarize, notes, { summarizer_url = "http://x/api" })
        end
        for _, name in ipairs({ "openai", "ollama", "cross_encoder" }) do asked(name, reranked, name) end
    end
    check("every embedding, summary and rerank adapter: nil and a reason for each null", wrong == nil, wrong)
    -- The whole way of an answer from TEI and from Cohere / Jina. Their index 0 failed every rerank that scored all the
    -- texts (the search then kept its order), and an answer without it moved the wrong memories up.
    notes = { { id = 1, title = "a", body = "one" }, { id = 2, title = "b", body = "two" }, { id = 3, title = "c", body = "three" } }
    local orders = {}
    for i, text in ipairs({ '[{"index":2,"score":0.9},{"index":0,"score":0.6},{"index":1,"score":0.1}]',
            '{"results":[{"index":2,"relevance_score":0.9},{"index":0,"relevance_score":0.6},{"index":1,"relevance_score":0.1}]}',
            '{"results":[{"index":1,"relevance_score":0.9}]}' }) do
        answers = text
        local out, why = reranked("cross_encoder")
        local ids = {}
        for j, r in ipairs(out or {}) do ids[j] = r.id end
        orders[i] = out and table.concat(ids, ",") or why
    end
    check("cross_encoder: a service's texts, counted from 0, are the memories it scored",
        table.concat(orders, " | ") == "3,1,2 | 3,1,2 | 2,1,3", table.concat(orders, " | "))
    -- What the server is sent: 6,000 characters of a memory (at 1,500 reranking lost to no reranking on long ones), and
    -- TEI told to cut a text over its model's limit instead of refusing them all.
    do
        local sent
        local far = { { id = 1, title = "t", body = ("x"):rep(5900) .. "THE ANSWER" .. ("y"):rep(3000) } }
        local spy = { request = function(_, opts) sent = json.decode(opts.body); return 200, '[{"index":0,"score":1}]' end }
        local before = package.loaded["luamemo.rerankers.cross_encoder"]
        package.loaded["luamemo.rerankers.cross_encoder"] = nil
        H.with(package.loaded, "luamemo.http", spy, function()
            require("luamemo.rerankers.cross_encoder").rerank("q", far, { rerank_url = "http://x/rerank" })
        end)
        package.loaded["luamemo.rerankers.cross_encoder"] = before
        local text = ((sent or {}).texts or {})[1] or ""
        check("cross_encoder sends the first 6,000 characters of a memory, and truncate", #text >= 6000 and #text <= 6010
            and text:find("THE ANSWER", 1, true) ~= nil and sent.truncate == true, #text)
        -- calibrate's limit: the median of three searches after a first, untimed one
        local P = require("luamemo.cli.probe")
        local util, clock, calls = require("luamemo.util"), 0, 0
        local function timed(times, cfg)
            clock, calls = 0, 0
            local slow = { rerank = function(_, hits)
                calls = calls + 1; clock = clock + times[calls] * 1000
                for _, h in ipairs(hits) do if h.body:find("staging database listens on", 1, true) then return { h } end end
            end }
            return H.with(package.loaded, "luamemo.rerank", slow, function()
                return H.with(util, "now_us", function() return clock end, function() return P.rerank_ready(cfg or {}) end)
            end)
        end
        local fast = timed({ 20000, 900, 2900, 9000 })
        check("calibrate --reranker: a slow first call (the model loads) and one outlier do not count", fast.ready
            and fast.ms == 2900 and calls == 4, tostring(fast.ms))
        local slow = timed({ 100, 3100, 3200, 100 })
        check("… over 3 s a search it stays off, and the time is said", not slow.ready and slow.ms == 3100
            and slow.reason:find("takes 3.1 s", 1, true) ~= nil, slow.reason)
        check("… two slow answers settle it: a third is not waited for", calls == 3, calls)
        local own = timed({ 100, 2000, 2100, 100 }, { rerank_timeout_ms = 1500 })
        check("… and so does one over the user's own timeout: a search would stop waiting", not own.ready
            and own.reason:find("the limit is 1.5 s, your MEMO_RERANK_TIMEOUT_MS", 1, true) ~= nil, own.reason)
        check("… a longer one does not raise the limit", not timed({ 100, 3100, 3200, 100 }, { rerank_timeout_ms = 60000 }).ready
            and timed({ 100, 2000, 2100, 100 }, { rerank_timeout_ms = 60000 }).ready)

        -- What a failure is answered with, through the adapter itself: its texts are what the hint goes by.
        local function said(status, body, err)
            local r = H.with(http, "request", function() return status, body, err end, function()
                return H.with(package.loaded, "luamemo.rerankers.cross_encoder", modules["rerankers.cross_encoder"], function()
                    return H.with(package.loaded, "luamemo.rerank", modules.rerank, function()
                        return P.rerank_ready({ rerank_url = "http://x/rerank" })
                    end)
                end)
            end)
            return r.ready == false and r.reason or "ready"
        end
        local HINTS = { key = "it wants a key", address = "the address must be the whole one", slow = "no answer in 30 s",
                        running = "is the server running" }
        local wrong_hint = {}
        for _, c in ipairs({
            { "key", 401, "who?" }, { "key", 403, "no" }, { "address", 404, "" }, { "address", 405, "" }, { "none", 500, "oops" },
            { "none", 429, "later" }, { "address", 200, "<html>" }, { "address", 200, '{"hello":1}' },
            { "slow", nil, nil, "http: timeout — http://x/rerank" }, { "running", nil, nil, "http: connection refused — http://x/rerank" },
        }) do
            local text, got = said(c[2], c[3], c[4]), {}
            for name, words in pairs(HINTS) do if text:find(words, 1, true) then got[#got + 1] = name end end
            if (table.concat(got, "+") ~= (c[1] == "none" and "" or c[1])) then wrong_hint[#wrong_hint + 1] = c[1] .. ": " .. text end
        end
        check("a failed check says what to do about it, and only what fits the failure", #wrong_hint == 0, table.concat(wrong_hint, "\n"))
    end
    -- A null among the scores: the server's own, and a model's answer inside the server's.
    wrong = nil
    for name, text in pairs({ cross_encoder = '{"results":[null]}', ollama = json.encode({ response = '{"scores":[null]}' }),
            openai = json.encode({ choices = { { message = { content = '{"scores":[null]}' } } } }) }) do
        answers = text
        asked(name, reranked, name)
    end
    answers = '[{"index":0,"score":1},null]'
    asked("cross_encoder", reranked, "cross_encoder")
    check("a null among a reranker's scores: nil and a reason", wrong == nil, wrong)
    local _, null_why = reranked("cross_encoder")
    answers = '[{"index":0,"score":1}]'
    check("… for the null, not for what stands before it", tostring(null_why):find("result 2 has no index", 1, true) ~= nil
        and reranked("cross_encoder") ~= nil, null_why)
    -- A null in a vector was stored as 0. Through luamemo.embed, which looks at every server's vector.
    local embed = modules.embed
    embed.configure({ embedder_url = "http://x/api", embedder_adapter = "ollama", embedder_model = "m", embed_dim = 3 })
    local function place(vector)
        answers = '{"embedding":' .. vector .. "}"
        local v, err, _, why = embed.embed("a text")
        return v == nil and why == "no_vector" and tostring(err):match("no usable number at place (%d+)") or json.encode(v)
    end
    local places = {}
    for i, v in ipairs({ "[null,1,2]", "[1,2,null]", "[null,null,null]", '[1,"2",3]', "[1,2,[3]]", "[true,1,2]", "[1,1e39,2]",
                         "[1,-1e39,2]" }) do places[i] = place(v) end
    check("a vector with something else than numbers a float can hold is refused, with the place",
        table.concat(places, " ") == "1 3 1 2 3 1 2 2", table.concat(places, " "))
    check("… one of numbers is taken as it is", place("[1,-0.5,3.4028234e38]") == "[1,-0.5,3.4028234e+38]",
        place("[1,-0.5,3.4028234e38]"))
end

-- =========================================================================
-- Task prompts (luamemo.embed): the embedder's own query / document instructions
-- =========================================================================
header("Embedding task prompts")

do
    local embed, common = require("luamemo.embed"), require("luamemo.federation.common")
    local gemma = { embedder_local = "gguf_ffi", embedder_model = "/m/embeddinggemma-300M-Q8_0.gguf", embed_dim = 768 }
    check("prompts: none by default", embed.prompts(gemma) == nil)
    gemma.embed_prompts = "auto"
    local p = embed.prompts(gemma)
    check("prompts auto: EmbeddingGemma's own", p and p.query == "task: search result | query: {text}"
        and p.document == "title: none | text: {text}")
    local nomic = embed.prompts({ embed_prompts = "auto", embedder_adapter = "ollama", embedder_model = "nomic-embed-text" })
    check("prompts auto: nomic-embed-text's own", nomic and nomic.query == "search_query: {text}"
        and nomic.document == "search_document: {text}")
    -- … also when luamemo runs a nomic GGUF in process (gguf_ffi): its prompts are the model's, whoever runs it
    local nomic_gguf = { embedder_local = "gguf_ffi", embedder_model = "/m/nomic-embed-text-v1.5.Q8_0.gguf",
        embed_dim = 768, embed_prompts = "auto" }
    local ng = embed.prompts(nomic_gguf)
    check("prompts auto: a nomic GGUF run in process (gguf_ffi) gets nomic's own, part of its embedder_sig",
        ng and ng.query == "search_query: {text}" and ng.document == "search_document: {text}"
        and common.embedder_sig(nomic_gguf) == "gguf_ffi|nomic-embed-text-v1.5.Q8_0.gguf|768|auto:nomic-embed",
        common.embedder_sig(nomic_gguf))
    check("prompts auto: none for an embedder without known prompts (hash)",
        embed.prompts({ embed_prompts = "auto", embedder_local = "hash" }) == nil)
    check("prompts: a custom JSON pair", (embed.prompts({ embed_prompts = '{"query":"Q: {text}","document":"D: {text}"}' })
        or {}).query == "Q: {text}")
    check("prompts: part of the embedding space (embedder_sig); without them the signature as before",
        common.embedder_sig(gemma) == "gguf_ffi|embeddinggemma-300M-Q8_0.gguf|768|auto:embeddinggemma"
        and common.embedder_sig({ embedder_local = "hash" }) == "hash||384")
    -- Applied: the query and the stored text get their own instruction.
    embed.configure({ embedder_local = "hash", embed_dim = 64, embed_prompts = '{"query":"Q: {text}","document":"D: {text}"}' })
    local q, d = embed.embed("deploys go through staging", "query"), embed.embed("deploys go through staging")
    embed.configure({ embedder_local = "hash", embed_dim = 64 })
    local q2, d2 = embed.embed("Q: deploys go through staging"), embed.embed("D: deploys go through staging")
    local function same(a, b) for i = 1, #a do if math.abs(a[i] - b[i]) > 1e-12 then return false end end return #a == #b end
    check("prompts: a query is embedded as its prompt, a stored text as its own", q and d and same(q, q2) and same(d, d2)
        and not same(q, d))
end

-- =========================================================================
-- index.format number rendering
-- =========================================================================
header("Index format numbers")

do
    -- Agents must see "path:351" for a line number, whatever the number type.
    local F = require("luamemo.index.format")
    check("format.num(351.0) = '351'", F.num(351.0) == "351", F.num(351.0))
    check("format.num(2.5) keeps the fraction", F.num(2.5) == "2.5", F.num(2.5))
    check("format.num('x') passes through", F.num("x") == "x")
    local sym = F.symbol_line({ title = "m.f", metadata = { path = "a.lua", line = 351.0, symbol_type = "function" } })
    check("symbol_line renders an integral float line as an integer",
        sym:find("a.lua:351  ", 1, true) ~= nil and not sym:find("351.0", 1, true), sym)
    local fl = F.file_line({ title = "a.lua", metadata = { path = "a.lua", lines = 87.0 } })
    check("file_line renders an integral float line count as an integer",
        fl:find("(87 lines)", 1, true) ~= nil, fl)
end

-- =========================================================================
header("Shared helpers (util / federation.common)")
do
    local util = require("luamemo.util")
    local r = util.redact_url
    check("redact_url: password masked, user kept", r("postgres://pg:secret@h:5432/db") == "postgres://pg:***@h:5432/db")
    check("redact_url: a bare userinfo (token) is masked whole", r("https://ghp_T0KEN@github.com/x") == "https://***@github.com/x")
    check("redact_url: a raw '@' in the password leaks nothing", r("postgres://u:p@w@h/db") == "postgres://u:***@h/db")
    check("redact_url: '@' in a query is not userinfo; text without URLs untouched",
        r("http://h/p?mail=a@b.c") == "http://h/p?mail=a@b.c" and r("user:dev@corp.io") == "user:dev@corp.io")
    check("redact_url: every URL in a message", r("a http://x:y@h1/ b http://z:w@h2/") == "a http://x:***@h1/ b http://z:***@h2/")
    check("redact_url: a credential query param is masked, an ordinary one kept",
        r("https://api/e?api_key=AIza9&model=m&keyword=cat") == "https://api/e?api_key=***&model=m&keyword=cat")
    -- write_private: a 0600 file, the parent dir created 0700, written atomically.
    local base = os.tmpname(); os.remove(base)
    local p = base .. "-wp/sub/secret.txt"
    local ok_wp = util.write_private(p, "s3cret")
    local function st(path)   -- octal mode: GNU stat -c, else BSD / macOS stat -f
        return (io.popen(("stat -c %%a %s 2>/dev/null || stat -f %%Lp %s"):format(path, path)):read("*a") or "")
            :gsub("%s+$", "")
    end
    local mode, dmode = st(p), st(base .. "-wp/sub")
    local rf = io.open(p); local got = rf and rf:read("*a"); if rf then rf:close() end
    check("util.write_private: 0600 file in a 0700 dir, content written", ok_wp == true and mode == "600"
        and dmode == "700" and got == "s3cret")
    check("util.write_private: no temp file left behind",
        tonumber((io.popen("ls " .. base .. "-wp/sub | wc -l"):read("*a"))) == 1)   -- (macOS pads the count)
    -- A dotfiles manager's symlink (~/.luamemorc → dotfiles/.luamemorc) is written through
    -- with follow_link: it was replaced by a plain file, and the dotfiles copy went stale.
    -- Without it the link is replaced and its target left alone.
    local function slurp(p) local h = io.open(p); local s = h and h:read("*a"); if h then h:close() end; return s end
    local function is_link(p) local r = os.execute("test -L " .. p); return r == 0 or r == true end
    os.execute(("mkdir -p %s-wp/dots && printf old > %s-wp/dots/rc && ln -s dots/rc %s-wp/rc && "
        .. "printf other > %s-wp/dots/other && ln -s dots/other %s-wp/rc2"):format(base, base, base, base, base))
    local ok_ln = util.write_private(base .. "-wp/rc", "new", { follow_link = true })
    check("util.write_private follow_link: a link to the user's own file stays; the target is written",
        ok_ln == true and is_link(base .. "-wp/rc") and slurp(base .. "-wp/dots/rc") == "new")
    -- through a directory linked with a final "/" (as tab completion writes it): the link is still followed
    local sq = util.shell_quote
    os.execute(("ln -s %s %s && ln -s dotslash/rc %s"):format(sq(base .. "-wp/dots/"), sq(base .. "-wp/dotslash"),
        sq(base .. "-wp/rc3")))
    local ok_sl = util.write_private(base .. "-wp/rc3", "via slash", { follow_link = true })
    check("util.write_private follow_link: also through a directory linked as \"dots/\"",
        ok_sl == true and is_link(base .. "-wp/rc3") and slurp(base .. "-wp/dots/rc") == "via slash")
    local ok_nf = util.write_private(base .. "-wp/rc2", "new")
    check("util.write_private: otherwise a link is replaced, its target left alone", ok_nf == true
        and not is_link(base .. "-wp/rc2") and slurp(base .. "-wp/dots/other") == "other")
    -- rc_set: the user's own ~/.luamemorc follows its link; a project's linked settings
    -- file (a downloaded folder pointing it at another of the user's files) is left alone.
    local ffi = require("ffi"); pcall(ffi.cdef, "int setenv(const char*, const char*, int);")
    local old_home = os.getenv("HOME")
    os.execute(("mkdir -p %s-wp/home/proj && printf '{\"theme\":1}\\n' > %s-wp/home/app.json && "
        .. "ln -s ../app.json %s-wp/home/proj/.luamemorc && ln -s ../dots/rc %s-wp/home/.luamemorc")
        :format(base, base, base, base))
    ffi.C.setenv("HOME", base .. "-wp/home", 1)
    local cli_common = require("luamemo.cli._common")
    local ok_home = cli_common.rc_set(base .. "-wp/home/.luamemorc", "MEMO_X", "1")
    local ok_proj, why_proj = cli_common.rc_set(base .. "-wp/home/proj/.luamemorc", "MEMO_X", "1")
    ffi.C.setenv("HOME", old_home, 1)
    check("rc_set: ~/.luamemorc is written through its link", ok_home == true
        and is_link(base .. "-wp/home/.luamemorc") and (slurp(base .. "-wp/dots/rc") or ""):find("MEMO_X=", 1, true))
    check("rc_set: a project's settings file that is a link is left alone (and what it points to)",
        ok_proj == nil and tostring(why_proj):find("symbolic link", 1, true)
        and slurp(base .. "-wp/home/app.json") == '{"theme":1}\n', tostring(why_proj))
    os.execute("rm -rf " .. base .. "-wp")
    check("util.env: the value, nil when unset or empty", util.env("HOME") == os.getenv("HOME")
        and util.env("LUAMEMO_SURELY_UNSET_VAR") == nil)
    -- Text cut at a byte count ended inside a character ("decis\195" of "decisão"):
    -- stored, sent to rerankers / embedders, shown to the agent as bytes that aren't text.
    local fix = util.fix_utf8
    local pt = "A decisão sobre a migração do serviço foi adiada."
    local all_ok = true
    for n = 1, #pt do
        if fix(util.cut_utf8(pt, n)) ~= util.cut_utf8(pt, n) or fix(util.clip(pt, n)) ~= util.clip(pt, n)
            or fix(require("luamemo.federation.common").clip(pt, n) or "") ~= (require("luamemo.federation.common").clip(pt, n) or "") then
            all_ok = false
        end
    end
    check("cut_utf8 / util.clip / common.clip never end inside a character (every cut length)", all_ok
        and util.cut_utf8(pt, 8) == "A decis" and util.cut_utf8("abc", 5) == "abc")
    -- calibrate's project scan: the directory went into `find` unquoted — one named
    -- x$(…)y ran the command, one with a space scanned nothing.
    local probe = require("luamemo.cli.probe")
    local pbase = os.tmpname(); os.remove(pbase)
    local spaced, evil, mark = pbase .. "-my proj", pbase .. "-x$(touch " .. pbase .. "-RAN)y", pbase .. "-RAN"
    for _, d in ipairs({ spaced, evil }) do
        os.execute(("mkdir -p %s && printf x > %s"):format(util.shell_quote(d .. "/src"), util.shell_quote(d .. "/src/a.lua")))
    end
    local c1, c2 = probe.scan_project(spaced).ext_census, probe.scan_project(evil).ext_census
    local ran = io.open(mark); if ran then ran:close() end
    check("calibrate's project scan: a directory with a space or $(…) in its name is scanned, nothing runs",
        not ran and (c1[1] or {}).ext == "lua" and (c2[1] or {}).ext == "lua", tostring(ran))
    os.execute(("rm -rf %s %s %s"):format(util.shell_quote(spaced), util.shell_quote(evil), util.shell_quote(mark)))
    check("fix_utf8: valid text unchanged; a broken byte, an overlong form, a surrogate → U+FFFD",
        fix(pt) == pt and fix("ab\195") == "ab\239\191\189" and fix("x\192\175y") == "x\239\191\189\239\191\189y"
        and fix("\237\160\128") == "\239\191\189\239\191\189\239\191\189" and fix("plain") == "plain")
    local safe, hostile = util.printable, "a\27[2J\r\nb\127"
    for c = 0x80, 0x9F do hostile = hostile .. util.utf8_char(c) end
    check("printable: every control character, U+0080 to U+009F too, becomes ? or what is asked; a loose byte U+FFFD; the rest stays",
        safe(hostile) == "a?[2J??b?" .. ("?"):rep(32) and safe("x\194\155y", " ") == "x y" and safe("x\155y") == "x\239\191\189y"
        and safe("é ñ \194\160…") == "é ñ \194\160…" and select("#", safe("a")) == 1, safe(hostile))
    -- The settings a project's .luamemorc may never set (they name code to run): the same
    -- list in cli/memo (bash) and luamemo.settings (Lua).
    local mf = io.open("cli/memo"); local memo_src = mf and mf:read("*a") or ""; if mf then mf:close() end
    local bash_list, lua_list = {}, {}
    for k in (memo_src:match('_RC_USER_ONLY="([^"]*)"') or ""):gmatch("%S+") do bash_list[#bash_list + 1] = k end
    for k in pairs(require("luamemo.settings").USER_ONLY) do lua_list[#lua_list + 1] = k end
    table.sort(bash_list); table.sort(lua_list)
    check("the user-only settings: cli/memo and luamemo.settings list the same ones",
        #lua_list >= 4 and table.concat(bash_list, ",") == table.concat(lua_list, ","),
        table.concat(bash_list, ",") .. " vs " .. table.concat(lua_list, ","))

    -- redact_secrets: what a pasted credential looks like is replaced before a memory is
    -- stored; ids, hashes and code stay as they are.
    local rs = util.redact_secrets
    local key = "sk-ant-api03-" .. ("Ab3x"):rep(10)
    check("redact_secrets: a prefixed API key", rs("use " .. key .. " now") == "use [redacted] now")
    check("redact_secrets: GitHub / AWS / Slack tokens", rs("ghp_" .. ("a1B2"):rep(9)) == "[redacted]"
        and rs("id AKIAIOSFODNN7EXAMPLE") == "id [redacted]" and rs("xoxb-" .. ("12ab"):rep(6)) == "[redacted]")
    check("redact_secrets: Bearer / Basic credentials keep their label",
        rs("Authorization: Bearer abcdef0123456789xyz") == "Authorization: Bearer [redacted]"
        and rs("Authorization: Basic dXNlcjpwYXNz") == "Authorization: Basic [redacted]")
    check("redact_secrets: a JWT", rs("t=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl x")
        == "t=[redacted] x")
    check("redact_secrets: a private-key block, also one cut off",
        rs("-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAb3Bl\n-----END OPENSSH PRIVATE KEY-----\nok") == "[redacted]\nok"
        and rs("x -----BEGIN RSA PRIVATE KEY----- MIIEowIBAAKCAQ") == "x [redacted]")
    check("redact_secrets: password= / API_KEY= / JSON \"secret\" values that mix letters and digits",
        rs('password=hunter2hunter OPENAI_API_KEY="abc123def456" "secret": "s3cr3tvalue"')
        == 'password=[redacted] OPENAI_API_KEY="[redacted]" "secret": "[redacted]"')
    -- The value of a metadata field, with the field's name: replaced where `name=value` in a text would be.
    local fields_ok = true
    for value, gone in pairs({ hunter2hunter = true, ["abc123def456, the old one"] = true, short1 = false, onlyletters = false,
            ["expires in 30 days"] = false, ["${PASSWORD_1}"] = false, ["{secret:github1}"] = false, ["config.pass1"] = false }) do
        if (rs(value, "db.Password") == "[redacted]") ~= gone or rs(value, "note") ~= value
            or (rs("password=" .. value) ~= "password=" .. value) ~= gone then fields_ok = value end
    end
    check("redact_secrets: a field's value, by the rule for a text", fields_ok == true, fields_ok)
    -- Names and values as people write them: what a text has redacted beside a "=", a field has too, and nothing else.
    local differ = {}
    for _, name in ipairs({ "password", "Database Password", "aws/secret", "password ", "DB_PASSWORD", '"token"', "secrets", "the note",
            "password hint", "x-api-key", "clientsecret", "" }) do
        for _, value in ipairs({ "hunter2hunter2", " hunter2hunter2", "'hunter2hunter2'", '"hunter2hunter2"', "$HUNTER_22", "(hunter2)" }) do
            local as_text = name .. "=" .. value
            if (rs(as_text) ~= as_text) ~= (rs(value, name) == "[redacted]") then differ[#differ + 1] = as_text end
        end
    end
    check("redact_secrets: a field and its value are read as in a text", #differ == 0, table.concat(differ, " · "))
    t0 = os.clock(); rs("hunter2hunter2", ("a"):rep(1048576) .. "!")
    check("redact_secrets: a field's name of any length costs nothing", os.clock() - t0 < 0.1, os.clock() - t0)
    check("redact_secrets: URL credentials (redact_url)",
        rs("postgres://bob:pa55word@db/x") == "postgres://bob:***@db/x")
    local keep = "commit 5219bac0f3e1d2c4b5a6978877665544332211aa uuid 123e4567-e89b-12d3-a456-426614174000 "
        .. "local token = args.token or self.access_token_v2; password = os.getenv(\"PW\") max_tokens = 4096 "
        .. "token: ${{ secrets.API_KEY }} sk-learn luamemo/embedders/native/bundle.lua snake_case_name_123"
    check("redact_secrets: SHAs, UUIDs, code, $VARIABLES and paths are left alone", rs(keep) == keep, rs(keep))
    check("redact_secrets: an AWS key id glued to other text; ASIA… words without a digit kept",
        rs("xAKIAIOSFODNN7EXAMPLE") == "[redacted]" and rs("ASIAPACIFICREGIONSXX") == "ASIAPACIFICREGIONSXX")
    -- has_token: the same shapes, as the org-proposal filter's check (one list for both).
    check("has_token: the scrubber's token shapes, not assignments or code",
        util.has_token(key) and util.has_token("Authorization: Basic dXNlcjpwYXNz")
        and util.has_token("-----BEGIN RSA PRIVATE KEY") and not util.has_token("password=hunter2hunter")
        and not util.has_token(keep) and not util.has_token("") and not util.has_token(nil))
    local big = ("0123456789abcdef"):rep(65536)
    local t0 = os.clock(); rs(big)
    check("redact_secrets: linear (1 MB without a break in well under a second)", os.clock() - t0 < 1,
        os.clock() - t0)
    check("util.exists / is_dir", util.exists("luamemo/util.lua") and not util.exists("luamemo/nope.lua")
        and util.is_dir("luamemo") and not util.is_dir("luamemo/util.lua"))
    -- util.ints: the values of a list that are numbers, as whole numbers (ids a caller or stored metadata hands in)
    check("util.ints: numbers and numeric strings floored, the rest left out; nil and {} give {}",
        table.concat(util.ints({ 3, "4", 5.9, "6.2", "x", true, {}, "0x10" }), ",") == "3,4,5,6,16"
        and #util.ints(nil) == 0 and #util.ints({}) == 0)
    -- util.is_symlink: the link itself, whatever it points at (and a name with spaces and quotes is quoted)
    local link_dir = os.tmpname(); os.remove(link_dir); os.execute(("mkdir -p %q"):format(link_dir))
    local plain, weird = link_dir .. "/plain file", link_dir .. "/it's a \"link\" $HOME"
    local pf = assert(io.open(plain, "w")); pf:write("x"); pf:close()
    local q = util.shell_quote
    os.execute(("ln -s %s %s; ln -s %s %s"):format(q(plain), q(weird), q(link_dir .. "/nowhere"), q(link_dir .. "/dangling")))
    check("util.is_symlink: a link (also dangling, also with a hostile name) is; a file, a directory, a missing path and nil are not",
        util.is_symlink(weird) and util.is_symlink(link_dir .. "/dangling") and not util.is_symlink(plain)
        and not util.is_symlink(link_dir) and not util.is_symlink(link_dir .. "/missing") and not util.is_symlink(nil)
        and not util.is_symlink(""))
    -- util.exists_path / is_writable / canonical / stat / mode (links followed; GNU or BSD stat)
    os.execute(("chmod 0640 %s"):format(q(plain)))
    check("util.exists_path: a file, a directory, a device and a link to a file exist; a dangling link and a missing path do not",
        util.exists_path(plain) and util.exists_path(link_dir) and util.exists_path("/dev/null") and util.exists_path(weird)
        and not util.exists_path(link_dir .. "/dangling") and not util.exists_path(link_dir .. "/missing") and not util.exists_path(nil))
    check("util.canonical: a link resolves to the file it names; a dangling link to its (absent) target; a new file to itself",
        util.canonical(weird) == util.canonical(plain) and util.canonical(plain):sub(-10) == "plain file"
        and util.canonical(link_dir .. "/dangling") == util.canonical(link_dir) .. "/nowhere"
        and util.canonical(link_dir .. "/new.json") == util.canonical(link_dir) .. "/new.json")
    check("util.canonical: a path through a missing directory cannot be followed (nil)", util.canonical(link_dir .. "/missing/x/y") == nil and util.canonical(nil) == nil)
    check("util.canonical: …nor through a file, or a link to one (the kernel's ENOTDIR)",
        util.canonical(plain .. "/x") == nil and util.canonical(weird .. "/x") == nil)
    check("util.real_dir: a directory's real path; a file, a link to one and a missing path are nil",
        util.real_dir(link_dir) == util.canonical(link_dir) and util.real_dir(plain) == nil
        and util.real_dir(weird) == nil and util.real_dir(link_dir .. "/missing") == nil)
    -- util.remove_under: rm -rf only on a direct child of the root it is given
    local box = link_dir .. "/box"
    os.execute(("mkdir -p %s %s %s"):format(q(box .. "/kid/deep"), q(box .. "/other"), q(link_dir .. "/bax/kid")))
    local refused = {
        { box, box }, { box, box .. "/" }, { box, box .. "/." }, { box, box .. "/.." }, { box, box .. "/kid/deep" },
        { box, box .. "/kid/../other" }, { box, link_dir .. "/boxy" }, { box, box .. "y/kid" }, { box, box .. "//kid" },
        { box, link_dir .. "/bax/kid" },   -- (as long as a child of box, outside it: only the prefix check stops it)
        { "", "/kid" }, { "/", "/kid" }, { "//", "/kid" }, { nil, box .. "/kid" }, { box, nil },
    }
    local real_execute, commands = os.execute, {}
    os.execute = function(cmd) commands[#commands + 1] = cmd; return real_execute(cmd) end   -- luacheck: ignore
    local refused_all = true
    for _, c in ipairs(refused) do
        if util.remove_under(c[1], c[2]) ~= false then refused_all = false; io.write("  removed: ", tostring(c[2]), "\n") end
    end
    os.execute = real_execute   -- luacheck: ignore
    check("util.remove_under: refuses the root itself, . and .., anything deeper, a path outside it (a sibling sharing "
        .. "its prefix or its length), an empty or / root and a non-string — before any command runs; nothing removed",
        refused_all and #commands == 0 and util.is_dir(box .. "/kid/deep") and util.is_dir(box .. "/other")
        and util.is_dir(link_dir .. "/bax/kid"), table.concat(commands, "; "))
    check("util.remove_under: a direct child goes (the root given with or without a final /), its siblings stay",
        util.remove_under(box .. "/", box .. "/kid") == true and not util.exists_path(box .. "/kid")
        and util.is_dir(box .. "/other") and util.remove_under(box, box .. "/other") and util.is_dir(box))
    -- macOS's realpath answers "file/." with the file's own path; real_dir must still say "not a directory"
    local real_realpath = util.realpath
    util.realpath = function(p) return real_realpath((p:gsub("/%.$", ""))) end
    local as_mac = util.real_dir(plain)
    local dir_as_mac = util.real_dir(link_dir)
    util.realpath = real_realpath
    check("util.real_dir: a file is not a directory even where realpath answers \"file/.\" (as on macOS)",
        as_mac == nil and dir_as_mac == util.canonical(link_dir), tostring(as_mac))
    -- a directory this user may enter but not list (0311) is still a directory (root lists everything: as a normal user)
    local is_root = util.sh("id -u") == "0"   -- (also for the unwritable-directory check below)
    if not is_root then
        local unlisted = link_dir .. "/unlisted"
        os.execute(("mkdir -p %s && chmod 0311 %s"):format(q(unlisted), q(unlisted)))
        check("util.real_dir: a directory this user cannot list is still a directory", util.real_dir(unlisted) ~= nil)
        os.execute(("chmod 0755 %s"):format(q(unlisted)))
    else
        check("running as root (lists everything): the unlisted-directory check runs in CI, as a normal user", true)
    end
    -- a final "/" names a directory: the path's own, or the target's of the link that ends it
    os.execute(("ln -s %s %s; ln -s nodir/ %s"):format(q("plain file/"), q(link_dir .. "/to_file_slash"), q(link_dir .. "/to_nodir")))
    check("util.canonical: a final / on a file, on a missing name, or in a link's target is nil; on a directory it resolves",
        util.canonical(plain .. "/") == nil and util.canonical(link_dir .. "/missing/") == nil
        and util.canonical(link_dir .. "/to_file_slash") == nil and util.canonical(link_dir .. "/to_nodir") == nil
        and util.canonical(link_dir .. "/") == util.canonical(link_dir),
        tostring(util.canonical(plain .. "/")) .. " " .. tostring(util.canonical(link_dir .. "/to_nodir")))
    os.execute(("mkdir -p %s && echo x > %s && ln -s slashdir/ %s"):format(q(link_dir .. "/slashdir"),
        q(link_dir .. "/slashdir/f"), q(link_dir .. "/to_dir_slash")))
    check("util.canonical: a link whose target ends in / resolves when it names a directory, alone or with a name after it",
        util.canonical(link_dir .. "/to_dir_slash") == util.canonical(link_dir .. "/slashdir")
        and util.canonical(link_dir .. "/to_dir_slash/f") == util.canonical(link_dir .. "/slashdir") .. "/f",
        tostring(util.canonical(link_dir .. "/to_dir_slash")) .. " " .. tostring(util.canonical(link_dir .. "/to_dir_slash/f")))
    check("util.canonical: a name that looks like an option is a path (not readlink's --version text)",
        util.canonical("--version") == util.canonical(".") .. "/--version", util.canonical("--version"))
    check("util.exec_ok: os.execute's success on LuaJIT (0) and with 5.2 compatibility (true), nothing else",
        util.exec_ok(0) and util.exec_ok(true) and not util.exec_ok(1) and not util.exec_ok(false) and not util.exec_ok(nil)
        and util.exec_ok(os.execute("true")) and not util.exec_ok(os.execute("false")))
    -- worked out in Lua (BSD `readlink -f` differs from GNU's: loops, missing directories, new names, `--`)
    os.execute(("ln -s loop_b %s; ln -s loop_a %s; ln -s 'plain file' %s; ln -s missing/x %s"):format(
        q(link_dir .. "/loop_a"), q(link_dir .. "/loop_b"), q(link_dir .. "/rel"), q(link_dir .. "/into_missing")))
    check("util.readlink: a link's target as written (relative too); a file, a missing path and nil are not links",
        util.readlink(link_dir .. "/rel") == "plain file" and util.readlink(link_dir .. "/dangling") == link_dir .. "/nowhere"
        and util.readlink(plain) == nil and util.readlink(link_dir .. "/missing") == nil and util.readlink(nil) == nil)
    check("util.canonical: a relative link resolves next to it; a loop and a link into a missing directory are nil",
        util.canonical(link_dir .. "/rel") == util.canonical(plain) and util.canonical(link_dir .. "/loop_a") == nil
        and util.canonical(link_dir .. "/into_missing") == nil and util.canonical(link_dir .. "/") == util.canonical(link_dir),
        tostring(util.canonical(link_dir .. "/loop_a")) .. " " .. tostring(util.canonical(link_dir .. "/into_missing")))
    -- a name directly under / (also as a dangling link's target), and `..` taken after the link before it is followed
    local rootname = "/luamemo-no-such-" .. util.random_hex(6)
    os.execute(("mkdir -p %s; ln -s %s %s; ln -s %s %s"):format(q(link_dir .. "/realsub"), q(rootname),
        q(link_dir .. "/to_root"), q(link_dir .. "/realsub"), q(link_dir .. "/sub")))
    check("util.canonical: a new name directly under /, also through a dangling link to it",
        util.canonical(rootname) == rootname and util.canonical(link_dir .. "/to_root") == rootname,
        tostring(util.canonical(rootname)) .. " " .. tostring(util.canonical(link_dir .. "/to_root")))
    check("util.canonical: link/.. is the parent of what the link names", util.canonical(link_dir .. "/sub/..")
        == util.canonical(link_dir), tostring(util.canonical(link_dir .. "/sub/..")))
    -- as many links as the kernel follows in one lookup (found here with cat, not assumed), and not one more: counted
    -- over the whole path, so a directory reached through a link leaves one fewer for the chain (as /tmp on macOS does
    -- for every path here)
    local chain = link_dir .. "/chain"
    os.execute(("mkdir -p %s && echo x > %s/c0 && ln -s chain %s"):format(q(chain), q(chain), q(link_dir .. "/via")))
    for i = 1, 64 do os.execute(("ln -s c%d %s/c%d"):format(i - 1, q(chain), i)) end
    -- (the limit is where cat says "Too many levels of symbolic links" — ELOOP, the same words on Linux and macOS —
    -- not any failure: once a cat failed for another reason at 22 links, and the check took 21 for the limit)
    local function kernel_limit(dir)
        for i = 1, 64 do
            local said
            for _ = 1, 3 do
                said = util.sh(("(LC_ALL=C cat %s/c%d 2>&1 >/dev/null && echo OK)"):format(q(dir), i))
                if said == "OK" or said:find("Too many levels of symbolic links", 1, true) then break end
            end
            if said:find("Too many levels of symbolic links", 1, true) then return i - 1 end
            if said ~= "OK" then return nil end   -- (neither: say so, never guess a limit)
        end
    end
    for _, dir in ipairs({ chain, link_dir .. "/via" }) do
        local limit = kernel_limit(dir)
        check(("util.canonical agrees with the kernel on a chain of links (%s): the longest it follows resolves, one more is nil")
            :format(dir == chain and "a real directory" or "a directory reached through a link"),
            limit and util.canonical(dir .. "/c" .. limit) == util.canonical(chain .. "/c0")
            and util.canonical(dir .. "/c" .. (limit + 1)) == nil,
            ("kernel limit %s: c%s → %s, c%s → %s"):format(tostring(limit), tostring(limit),
                tostring(limit and util.canonical(dir .. "/c" .. limit)), tostring(limit and limit + 1),
                tostring(limit and util.canonical(dir .. "/c" .. (limit + 1)))))
    end
    if not is_root then
        local ro = link_dir .. "/ro"
        os.execute(("mkdir -p %s && chmod 0555 %s"):format(q(ro), q(ro)))
        check("util.is_writable: a 0555 directory is not writable (as a normal user)", not util.is_writable(ro))
        os.execute(("chmod 0755 %s"):format(q(ro)))
    else
        check("running as root: the read-only directory check of util.is_writable runs in CI", true)
    end
    local lnk_mode = util.mode(weird)
    check("util.mode follows a link: the file's 640, not the link's own 777", util.mode(plain) == "640" and lnk_mode == "640", lnk_mode)
    check("util.stat inode: the same for a file and a link to it", util.stat(plain, "inode") ~= nil and util.stat(weird, "inode") == util.stat(plain, "inode"))
    local missing_mode = util.mode(link_dir .. "/missing")
    check("util.mode of a missing path is nil", missing_mode == nil)
    check("util.stat prints nothing on stderr for a missing path", (function()
        local p = io.popen(("%s -e %s 2>&1"):format(q(require("eval.tests._harness").lua_bin()), q('package.path="./?.lua;./?/init.lua;"..package.path; '
            .. 'io.write(tostring(require("luamemo.util").mode(' .. ("%q"):format(link_dir .. "/missing") .. ')))')))
        local o = p:read("*a"); p:close(); return o == "nil"
    end)())
    check("util.stat refuses an unknown field", not pcall(util.stat, plain, "colour"))
    check("util.is_writable: this directory and a file in it are; a missing path is not",
        util.is_writable(link_dir) and util.is_writable(plain) and not util.is_writable(link_dir .. "/missing") and not util.is_writable(nil))
    os.execute(("rm -rf %q"):format(link_dir))
    local r1, r2 = util.random_hex(16), util.random_hex(16)
    check("util.random_hex: 2n hex digits, a new value each call (one helper: db id, temp names)",
        #r1 == 32 and r1:match("^%x+$") ~= nil and r1 ~= r2, r1)
    check("util.to_hex / from_hex round trip", util.to_hex("\0\1\255A") == "0001ff41"
        and util.from_hex("0001ff41") == "\0\1\255A")
    local common = require("luamemo.federation.common")
    check("common.clip: trims, truncates, nil when absent / blank",
        common.clip("  abc  ", 10) == "abc" and common.clip("abcdef", 3) == "abc" and common.clip("   ", 5) == nil
        and common.clip(nil, 5) == nil)
    check("common.int_array: table or Postgres text", table.concat(common.int_array("{3,-4,5}"), ",") == "3,-4,5"
        and table.concat(common.int_array({ "7", 8 }), ",") == "7,8")
    check("common.manifest_digest: order-independent, version-sensitive",
        common.manifest_digest({ { 1, 10 }, { 2, 20 } }) == common.manifest_digest({ { 2, 20 }, { 1, 10 } })
        and common.manifest_digest({ { 1, 10 } }) ~= common.manifest_digest({ { 1, 11 } }))
end

-- =========================================================================
-- Benchmark metrics (eval/metrics.lua): miss rate, bytes to the hit
-- =========================================================================
header("Benchmark metrics")

do
    local metrics = require("eval.metrics")
    local ops, json = require("luamemo.ops"), require("luamemo.json")
    local function row(i, body)
        return { id = i, title = "t" .. i, body = body or ("body " .. i), kind = "fact", scope = "s",
                 tier = 1, score = 0.5, metadata = { lm_rank = 3, sid = "x/" .. i },
                 created_at = "2026-10-21 10:00:00.123+00" }
    end
    local rows = {}
    for i = 1, 12 do rows[i] = row(i) end

    -- The agent's bytes: the server's list of compact rows, as its tool result text.
    local compact = {}
    for i = 1, 10 do compact[i] = ops.compact_row(rows[i], ops.BODY_CAP) end
    local text = json.encode(json.list(compact))
    if json.encode("/") == '"\\/"' then text = text:gsub("\\/", "/") end
    local sum = 0
    for i = 1, 10 do sum = sum + metrics.row_bytes(rows[i]) end
    check("row_bytes: 10 rows = the server's JSON array of them ('[' + ']' − the last comma)",
        sum + 1 == #text, ("sum=%d text=%d"):format(sum, #text))
    local long = row(1, ("é"):rep(3000))
    check("row_bytes: a long body is counted at the server's cap (BODY_CAP), not whole",
        metrics.row_bytes(long) < 6000 / 2 + 400 and metrics.row_bytes(long) > ops.BODY_CAP,
        metrics.row_bytes(long))
    check("row_bytes: internal lm_* metadata is not counted (the server drops it)",
        metrics.row_bytes(row(1)) == metrics.row_bytes((function() local r = row(1)
            r.metadata = { sid = "x/1" }; return r end)()))

    local m = metrics.new()
    metrics.record(m, 1, rows)       -- hit at 1
    metrics.record(m, 3, rows)       -- hit at 3
    metrics.record(m, 12, rows)      -- found, but past the limit: a miss for the agent
    metrics.record(m, nil, rows)     -- not found
    metrics.record(m, nil, {})       -- nothing returned
    local s = metrics.summary(m)
    local b1, b3 = metrics.row_bytes(rows[1]), 0
    for i = 1, 3 do b3 = b3 + metrics.row_bytes(rows[i]) end
    local b10 = 0
    for i = 1, 10 do b10 = b10 + metrics.row_bytes(rows[i]) end
    check("summary: R@k and MRR as before", s["recall@1"] == 1 / 5 and s["recall@5"] == 2 / 5
        and s["recall@20"] == 3 / 5 and math.abs(s.mrr - (1 + 1 / 3 + 1 / 12) / 5) < 1e-9, json.encode(s))
    check("summary: miss_rate = 1 − R@limit (a rank past the limit is a miss)",
        s.miss_rate == 3 / 5 and math.abs(s.miss_rate - (1 - s["recall@10"])) < 1e-9, s.miss_rate)
    check("summary: bytes_to_hit = rows 1..rank, hits only", s.bytes_to_hit_mean == (b1 + b3) / 2
        and s.bytes_to_hit_median == (b1 + b3) / 2 and s.bytes_to_hit_p90 == b3, json.encode(s))
    check("summary: est_tokens = bytes / 4", s.est_tokens_to_hit_mean == s.bytes_to_hit_mean / 4)
    check("summary: bytes_on_miss = the limit's rows (an empty result costs 0)",
        s.bytes_on_miss_mean == (b10 + b10 + 0) / 3, s.bytes_on_miss_mean)
    check("summary: tail_misses only counts the not-found", s.tail_misses == 2 and s.limit == 10)
    local e = metrics.summary(metrics.new({ ks = { 1, 3 } }))
    check("summary: no questions — zeros, absent byte figures, the line says —",
        e.n_questions == 0 and e.miss_rate == 0 and e.bytes_to_hit_mean == nil and e["recall@3"] == 0
        and metrics.line(e):find("mean=—", 1, true) ~= nil, metrics.line(e))
    check("line: the figures in one line", metrics.line(s):find("miss=60.0%", 1, true) ~= nil, metrics.line(s))
end

-- =========================================================================
io.write(string.format("\n%d passed, %d failed\n", pass, fail))
if fail > 0 then os.exit(1) end
