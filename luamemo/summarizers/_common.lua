-- luamemo.summarizers._common
--
-- Shared helpers for LLM-based summarizer adapters (ollama, openai, ...).
-- Centralises memory-list formatting so both adapters produce identical
-- output and any future change to the body clip length or line format
-- only needs to happen in one place.

local util = require("luamemo.util")

local M = {}

--- Build an array of formatted memory lines for inclusion in a prompt.
-- Each entry is of the form "[N] Title\nBody (clipped)".
-- The caller is responsible for joining and wrapping in a prompt or
-- chat-messages array as appropriate for their API.
-- @param memories   table   Array of {title, body} memory rows
-- @param body_clip  number  Maximum characters per body (default 1500)
-- @return table             Array of strings, one per memory
function M.build_memory_lines(memories, body_clip)
    body_clip = body_clip or 1500
    local lines = {}
    for i, m in ipairs(memories) do
        lines[#lines + 1] = string.format("[%d] %s\n%s",
            i,
            m.title or "",
            util.clip(m.body or "", body_clip))
    end
    return lines
end

--- The instruction a summarizer model is given for a batch of memories — one text for every backend (Ollama,
--- the in-process model), so what differs between them is the model, not the prompt; but for one line. Asks for JSON
--- `{ "title": …, "body": … }`. body_limit: that line, a body under so many characters, for a model that needs it
--- (summarizers/gguf.lua: luamemo's own engine); worded and placed as it was measured (plan Phase 8.6).
function M.summary_prompt(memories, body_clip, body_limit)
    local lines = {
        "Summarise the following memories into a single concise note.",
        "Preserve concrete facts (names, IDs, dates, decisions).",
        "Output JSON: { \"title\": \"...\", \"body\": \"...\" }.",
        "",
        "Memories:",
    }
    if body_limit then
        table.insert(lines, 2, ("Keep the body under %d characters: the most important facts only."):format(body_limit))
    end
    for _, line in ipairs(M.build_memory_lines(memories, body_clip or 1500)) do
        lines[#lines + 1] = line
    end
    return table.concat(lines, "\n")
end

-- A title or body with no words in it: empty, or only dots and ellipses — the prompt's own `"..."` placeholders.
local function empty_text(s)
    return (s:gsub("%s", ""):gsub("%.", ""):gsub("\226\128\166", "")) == ""   -- (\226\128\166 is "…")
end

--- The summary a model's decoded answer holds → { title, body } | nil, why. A title and a body, both strings with
--- words in them: a small model often answers with the prompt's own format line (`{ "title": "...", "body": "..." }`,
--- 3 of 12 batches for SmolLM2-360M, plan Phase 3.1), and stored as a summary that placeholder would archive the memories it
--- replaced and, holding none of their facts, get them deleted at the fold review. Every adapter checks with this.
function M.summary_of(t)
    if type(t) ~= "table" then return nil, "not a JSON object" end
    if type(t.title) ~= "string" or type(t.body) ~= "string" then return nil, "no title and body strings" end
    if empty_text(t.body) or empty_text(t.title) then return nil, "an empty title or body (the prompt's placeholder?)" end
    return t
end

--- The adapter a config means: its summarizer_adapter, with `auto` resolved — the shared language model
--- (MEMO_GEN_MODEL, luamemo.llm) when one is configured and the runtime loads, else noop. ONE place decides, so
--- the summarizer, consolidate's merge and the digest's synthesis cannot disagree.
function M.adapter_name(cfg)
    local name = cfg and cfg.summarizer_adapter
    if name == nil or name == "" then return "noop" end
    if name == "auto" then
        return require("luamemo.llm").available(cfg) and "gguf" or "noop"
    end
    return name
end

return M
