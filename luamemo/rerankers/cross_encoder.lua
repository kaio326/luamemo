-- luamemo.rerankers.cross_encoder
--
-- HTTP rerank adapter for cross-encoder rerankers served via a sidecar
-- process. The reference target is HuggingFace's
-- `text-embeddings-inference` (TEI) running a model like
-- `BAAI/bge-reranker-v2-m3`. TEI exposes a native `/rerank` endpoint:
--
--   POST {rerank_url}
--   {"query":"...","texts":["doc1","doc2",...],"raw_scores":false}
--   -> [{"index":2,"score":0.91}, {"index":0,"score":0.62}, ...]
--
-- The same payload shape is also accepted (loosely) by Cohere /
-- Jina rerank endpoints, with an extra `model` field. We send both
-- and let the server ignore unknown keys.
--
-- This adapter is opt-in: callers must set `rerank_url` to the
-- sidecar's `/rerank` URL. There is NO Ollama fallback because
-- Ollama (as of 0.23.x) does not host cross-encoder reranker models.
-- luamemo ships and recommends no such server or model: it is the user's own, at their own risk (owner, 2026-12-29;
-- the house reranker is plan 10.3). `memo calibrate --reranker URL` checks one, times it and switches it on.
--
-- Settings (memo config set, or .luamemorc):
--   MEMO_RERANK_ADAPTER=cross_encoder
--   MEMO_RERANK_URL=http://127.0.0.1:8080/rerank          (TEI sidecar)
--   MEMO_RERANK_MODEL=BAAI/bge-reranker-v2-m3            (optional)
--   MEMO_RERANK_HEADERS={"Authorization": "Bearer {secret:NAME}"}   (optional — a hosted Cohere / Jina)
--
-- See `eval/sidecars/tei.md` for the docker-compose stub.
--
-- Contract: rerank(query, hits, cfg) -> { {index, score}, ... }, err

local json = require("luamemo.json")
local http  = require("luamemo.http")
local util  = require("luamemo.util")

local M = {}

-- How much of a memory the reranker reads, in characters. At 1,500 it did not see the answer in long memories and made
-- searches worse than no reranker (LoCoMo: right memory first 62.9 % without, 54.0 % at 1,500, 77.9 % at 6,000;
-- RETRIEVAL_TUNING.md). calibrate's check times a server with texts of this length (cli/probe.lua).
M.CHUNK_MAX = 6000
local clip  = util.clip

local function build_text(h)
    local title = clip(h.title or "", 200)
    local body  = clip(h.body  or "", M.CHUNK_MAX)
    if title == "" then return body end
    if body  == "" then return title end
    return title .. "\n" .. body
end

-- Parse two known response shapes:
--   1. TEI native:    [{"index":N,"score":F}, ...]
--   2. Cohere/Jina:   {"results":[{"index":N,"relevance_score":F},...]}
-- These services count the texts from 0, luamemo.rerank from 1. (Passed on as it came, an answer
-- with all the texts was refused for its index 0, and any other moved the wrong memories up.)
local function parse_response(body_text)
    local parsed = json.decode(body_text)
    if type(parsed) ~= "table" then
        return nil, "cross_encoder: response is not JSON"
    end
    local list = type(parsed.results) == "table" and parsed.results or parsed
    if #list == 0 then return nil, "cross_encoder: unrecognised response shape" end
    local out = {}
    for i, r in ipairs(list) do
        local index = type(r) == "table" and tonumber(r.index)
        if not index then return nil, ("cross_encoder: result %d has no index"):format(i) end
        out[i] = { index = index + 1, score = tonumber(r.relevance_score or r.score) or 0 }
    end
    return out
end

function M.rerank(query, hits, cfg)
    if type(hits) ~= "table" or #hits == 0 then return {} end
    local url = cfg.rerank_url
    if not url then
        return nil, "cross_encoder.rerank: rerank_url not set "
            .. "(point at a TEI /rerank sidecar)"
    end

    local texts = {}
    for i, h in ipairs(hits) do texts[i] = build_text(h) end

    local req_body = json.encode({
        model      = cfg.rerank_model,   -- nil for TEI; required for Cohere/Jina
        query      = query,
        texts      = texts,              -- TEI key
        documents  = texts,              -- Cohere/Jina key (server ignores extras)
        raw_scores = false,
        truncate   = true,               -- TEI: a text over the model's own limit is cut, not the whole call refused
    })

    local secrets = require("luamemo.secrets")
    local extra, xerr = secrets.resolve_headers(cfg.rerank_headers)   -- {secret:NAME} → the vault
    if not extra then return nil, "cross_encoder.rerank: " .. xerr end
    local headers = { ["Content-Type"] = "application/json" }
    for k, v in pairs(extra) do headers[k] = v end

    local status, body, err = http.request(url, {
        method = "POST", body = req_body, headers = headers,
        timeout_ms = cfg.rerank_timeout_ms or 30000,
    })
    local ok, herr = util.check_http(status, body, err, "cross_encoder.rerank")
    if not ok then return nil, secrets.scrub(herr, extra) end

    local out, perr = parse_response(body)
    if not out then return nil, perr end
    return out
end

return M
