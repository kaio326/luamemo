-- luamemo.rules_fit
-- Which of a repository's rules (luamemo.rules_sync) a memory search answers with, beside its memories. The rules never
-- take a memory's place: they come in a field of their own (`rules`), so nothing the memories' ranking or a reranker
-- does moves them, and they move nothing.
--
--   pick(query, found, rows, opts)    → at most MAX_RULES × { file, section, about, text }
--       A rule fits when it would stand among the first PLACES had it been ranked with the memories: the same two signals
--       (meaning, words), the same weights, brought to one scale by the largest of both. So no threshold has to be set for
--       an embedder. Measured 2026-12-31 on 50 real questions and 30 about rules (EmbeddingGemma 2): 10 of the 50 get a
--       rule, 21 of the 30 the one they are about; with 5 places 11 and 22.
--       found: the memories that were candidates, rows: the rules'; row.file: the file the rule is from (luamemo.rules'),
--       of which rules.about gives `about`. opts.fit(row) → how well a row of either matches (store.blender).
--       One rule is told once: a project often keeps the same rules for several tools, a file each. opts.known: rules the
--       client has already (loaded_by), no copy of which is told either | nil; opts.alike(row, others): does one of the
--       others say the same as row? (nil: only when their texts are equal)
--   excerpt(text, query)              → the part of a rule that has the question's words, at most CHARS bytes
--   loaded_by(client, files)          → { [path] = true }: the always-on files this MCP client shows its agent by itself
--                                       (client: its clientInfo name | nil). They would only be said twice.

local util = require("luamemo.util")

local M = {}

M.MAX_RULES = 2
M.PLACES    = 3
M.CHARS     = 500

-- What a client loads at the start of a session, by its documentation (read 2026-12-31): the tools of luamemo.rules' files.
-- A client that is not listed gets every rule that fits. (Cursor's name has "vscode" in it: it comes first.)
local LOADS = {
    { "claude%-code",         { claude = true } },
    { "cursor",               { cursor = true, agents = true } },
    { "copilot",              { copilot = true, agents = true } },
    { "vscode",               { copilot = true, agents = true } },
    { "visual studio code",   { copilot = true, agents = true } },
}

function M.loaded_by(client, files)
    local out, tools = {}, nil
    local name = type(client) == "string" and client:lower() or ""
    for _, l in ipairs(LOADS) do if not tools and name:find(l[1]) then tools = l[2] end end
    if not tools then return out end
    local own = false
    for _, f in ipairs(files) do
        if f.when == "always" and tools[f.tool] then out[f.path], own = true, true end
    end
    -- (Claude Code reads AGENTS.md where there is no CLAUDE.md)
    if tools.claude and not own then
        for _, f in ipairs(files) do if f.when == "always" and f.tool == "agents" then out[f.path] = true end end
    end
    return out
end

-- The question's words, as a set (kg.for_query's rule: no stop words, no plural "s")
local function words_of(text)
    local set = {}
    for _, w in ipairs(require("luamemo.kg")._words(text)) do set[w] = true end
    return set
end

function M.excerpt(text, query)
    if #text <= M.CHARS then return text end
    local want, lines = words_of(query), {}
    for line in (text .. "\n"):gmatch("(.-)\n") do lines[#lines + 1] = line end
    local best, most = 1, 0
    for i, line in ipairs(lines) do
        local n = 0
        for w in pairs(words_of(line)) do if want[w] then n = n + 1 end end
        if n > most then best, most = i, n end
    end
    local part = table.concat(lines, "\n", best)
    -- (a line longer than the excerpt, as a paragraph on one line is: from a little before the first of the words)
    if #lines[best] > M.CHARS and most > 0 then
        local low, first = lines[best]:lower(), nil
        for w in pairs(want) do
            local at = low:find(w, 1, true)
            if at and (not first or at < first) then first = at end
        end
        if first and first > M.CHARS / 2 then
            local from = low:find(" ", first - math.floor(M.CHARS / 4), true) or first
            return "…" .. util.clip(part:sub(from + 1), M.CHARS)
        end
    end
    return (best > 1 and "…" or "") .. util.clip(part, M.CHARS)
end

function M.pick(query, found, rows, opts)
    local memories, ranked = {}, {}
    for i, r in ipairs(found) do memories[i] = opts.fit(r) end
    for i, r in ipairs(rows) do ranked[i] = { row = r, fit = opts.fit(r) } end
    table.sort(ranked, function(a, b)
        if a.fit ~= b.fit then return a.fit > b.fit end
        return a.row.id < b.row.id
    end)
    local out, heard = {}, {}   -- heard: what the client has, or is told here
    for i, r in ipairs(opts.known or {}) do heard[i] = r end
    local function is_heard(row)
        for _, r in ipairs(heard) do if r.body == row.body then return true end end
        return #heard > 0 and opts.alike ~= nil and opts.alike(row, heard)
    end
    for _, c in ipairs(ranked) do
        local place = 1
        for _, m in ipairs(memories) do if m > c.fit then place = place + 1 end end
        if #out == M.MAX_RULES or place > M.PLACES or c.fit <= 0 then break end
        if not is_heard(c.row) then
            heard[#heard + 1] = c.row
            out[#out + 1] = { file = c.row.file.path, section = c.row.title, about = require("luamemo.rules").about(c.row.file),
                              text = M.excerpt(c.row.body, query) }
        end
    end
    return out
end

return M
