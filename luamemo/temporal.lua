-- luamemo.temporal
-- Natural-language temporal expression parser + proximity boost helper.
--
-- Public API:
--   temporal.parse(query_str [, now_epoch])
--     → { since = epoch, until_ = epoch, focus = epoch, reach = N [, running = true] } | nil
--     `focus` is the instant the ranking prefers and `reach` the distance (seconds, at least 1)
--     at which a memory's closeness to it falls to 0. A period that is over ("last month",
--     "in June", "yesterday", "last week") is ranked by closeness to its middle (focus = the
--     middle, reach = half its span). Any period that includes now ("today", "this week / month /
--     year", "past week", "recently", "last N days / weeks / months / years", "in 2026" or "2026"
--     during 2026) is `running`: it ends at now and ranks its newest memories first (until_ =
--     focus = now, reach = now - since). Before 2026-11 a running period was also ranked around
--     its middle, so from the 16th "this month" put a memory from the 15th above today's.
--     `now_epoch` defaults to now (tests pass a fixed one) by util.now_us, the clock that dates the memories: os.time()
--     turns to the next second up to some ms later, and a memory written in those would be after now.
--
--   temporal.closeness(epoch, window) → 0..1   (1 at the focus, 0 at `reach` or more away, and 0
--     after now in a running period) — the one rule the temporal leg and proximity_boost share
--
--   temporal.proximity_boost(row_created_at_epoch, window, alpha)
--     → multiplier   (1 + alpha*(closeness - 0.5), default alpha = 0.2)
--
-- Zero external dependencies.  Pure Lua 5.1.

local util = require("luamemo.util")

local M = {}

-- ---------------------------------------------------------------------------
-- Utilities
-- ---------------------------------------------------------------------------

-- Return seconds since epoch for midnight of a date given as a table
-- { year, month, day }.
local function date_epoch(y, m, d)
    return os.time({ year = y, month = m, day = d, hour = 0, min = 0, sec = 0 })
end

-- The {since, until_} window `half_secs` seconds on each side of `center_epoch`.
local function sym_window(center_epoch, half_secs)
    return { since = center_epoch - half_secs, until_ = center_epoch + half_secs }
end

-- A whole calendar day starting at midnight `since`.
local function day_window(since)
    return { since = since, until_ = since + 86399 }
end

-- Return a window spanning a whole calendar month (y, m).
local function month_window(y, m)
    -- Next month's first day minus one second.
    local next_m = m == 12 and 1 or m + 1
    local next_y = m == 12 and y + 1 or y
    return { since = date_epoch(y, m, 1), until_ = date_epoch(next_y, next_m, 1) - 1 }
end

-- Return a window spanning a whole year y.
local function year_window(y)
    return { since = date_epoch(y, 1, 1), until_ = date_epoch(y + 1, 1, 1) - 1 }
end

-- Where the ranking of window `w` looks, given now `t` (see the header): a period that contains
-- now ends at now and prefers its newest memories; a past one prefers its middle.
local function set_focus(w, t)
    if w.since <= t and t <= w.until_ then
        w.until_, w.running = t, true
        w.focus, w.reach = t, math.max(1, t - w.since)   -- at least 1 s: at the very start of a period, t == since
    else
        w.reach = math.max(1, math.floor((w.until_ - w.since) / 2))
        w.focus = w.since + w.reach
    end
    return w
end

-- Month name → number.
local MONTH_NUM = {
    january = 1, february = 2, march = 3, april = 4, may = 5, june = 6,
    july = 7, august = 8, september = 9, october = 10, november = 11,
    december = 12,
    jan = 1, feb = 2, mar = 3, apr = 4, jun = 6, jul = 7, aug = 8,
    sep = 9, oct = 10, nov = 11, dec = 12,
}

-- Season → {start_month, end_month} in the Northern Hemisphere.
local SEASON = {
    spring = { 3,  5 },
    summer = { 6,  8 },
    autumn = { 9, 11 },
    fall   = { 9, 11 },
    winter = { 12, 2 },  -- December–February (wraps year)
}

local function season_window(season_name, reference_year)
    local s = SEASON[season_name:lower()]
    if not s then return nil end
    local sm, em = s[1], s[2]
    local sy = reference_year
    local ey = reference_year
    -- winter: Dec ref_year .. Feb (ref_year+1)
    if sm > em then ey = sy + 1 end
    return { since = date_epoch(sy, sm, 1), until_ = date_epoch(ey, em + 1, 1) - 1 }
end

-- ---------------------------------------------------------------------------
-- Rule table  { pattern, resolver(captures, now_epoch) → window | nil }
-- Rules are tried in order; the first match wins.
-- Pattern matching uses string.lower(query) so case is irrelevant.
-- Captures in patterns use () for plain Lua patterns.
-- ---------------------------------------------------------------------------

local RULES = {}

local function rule(pat, fn)
    RULES[#RULES + 1] = { pat = pat, fn = fn }
end

-- "today"
rule("today", function(_, t)
    local d = os.date("*t", t)
    return day_window(date_epoch(d.year, d.month, d.day))
end)

-- "yesterday"
rule("yesterday", function(_, t)
    local d = os.date("*t", t - 86400)
    return day_window(date_epoch(d.year, d.month, d.day))
end)

-- "recently" → last 30 days
rule("recently", function(_, t)
    return sym_window(t - 15 * 86400, 15 * 86400)
end)

-- "last N days/weeks/months/years"
rule("last (%d+) days?", function(caps, t)
    local n = tonumber(caps[1])
    if not n then return nil end
    return sym_window(t - n * 86400 / 2, math.floor(n * 86400 / 2))
end)
rule("last (%d+) weeks?", function(caps, t)
    local n = tonumber(caps[1])
    if not n then return nil end
    return sym_window(t - n * 7 * 86400 / 2, math.floor(n * 7 * 86400 / 2))
end)
rule("last (%d+) months?", function(caps, t)
    local n = tonumber(caps[1])
    if not n then return nil end
    local half = math.floor(n * 30.44 * 86400 / 2)
    return sym_window(t - half, half)
end)
rule("last (%d+) years?", function(caps, t)
    local n = tonumber(caps[1])
    if not n then return nil end
    local half = math.floor(n * 365.25 * 86400 / 2)
    return sym_window(t - half, half)
end)

-- "last week"  → the most-recent full Mon–Sun week
rule("last week", function(_, t)
    return sym_window(t - 10.5 * 86400, math.floor(3.5 * 86400))
end)

-- "last month" → the most-recent calendar month
rule("last month", function(_, t)
    local d  = os.date("*t", t)
    local pm = d.month - 1
    local py = d.year
    if pm < 1 then pm = 12; py = py - 1 end
    return month_window(py, pm)
end)

-- "last year"  → the previous calendar year
rule("last year", function(_, t)
    local d = os.date("*t", t)
    return year_window(d.year - 1)
end)

-- "this week"
rule("this week", function(_, t)
    return sym_window(t - 3.5 * 86400, math.floor(3.5 * 86400))
end)

-- "this month"
rule("this month", function(_, t)
    local d = os.date("*t", t)
    return month_window(d.year, d.month)
end)

-- "this year"
rule("this year", function(_, t)
    local d = os.date("*t", t)
    return year_window(d.year)
end)

-- "past week / past month / past year"
rule("past week", function(_, t)
    return sym_window(t - 3.5 * 86400, math.floor(3.5 * 86400))
end)
rule("past month", function(_, t)
    local d = os.date("*t", t)
    local pm = d.month - 1
    local py = d.year
    if pm < 1 then pm = 12; py = py - 1 end
    return month_window(py, pm)
end)
rule("past year", function(_, t)
    local d = os.date("*t", t)
    return year_window(d.year - 1)
end)

-- "last spring / summer / autumn / fall / winter"
rule("last (spring)", function(caps, t)
    local d = os.date("*t", t)
    return season_window(caps[1], d.year - 1)
end)
rule("last (summer)", function(caps, t)
    local d = os.date("*t", t)
    return season_window(caps[1], d.year - 1)
end)
rule("last (autumn)", function(caps, t)
    local d = os.date("*t", t)
    return season_window(caps[1], d.year - 1)
end)
rule("last (fall)", function(caps, t)
    local d = os.date("*t", t)
    return season_window(caps[1], d.year - 1)
end)
rule("last (winter)", function(caps, t)
    local d = os.date("*t", t)
    return season_window(caps[1], d.year - 1)
end)

-- "in <month name>" → most recent occurrence of that month
-- %f[%a] is a Lua frontier pattern: matches the empty position between a
-- non-alpha char and an alpha char, ensuring "in" starts a word.  Without
-- this guard, patterns like "in (mar)" match inside "gin martini" or
-- "contain 2024", causing false-positive temporal windows.
rule("%f[%a]in%s+(january)", function(caps, t)
    local mn = MONTH_NUM[caps[1]]
    if not mn then return nil end
    local d = os.date("*t", t)
    local y = d.year
    if d.month <= mn then y = y - 1 end
    return month_window(y, mn)
end)
for _, mname in ipairs({
    "february","march","april","may","june","july",
    "august","september","october","november","december",
    "jan","feb","mar","apr","jun","jul","aug","sep","oct","nov","dec",
}) do
    rule("%f[%a]in%s+(" .. mname .. ")", function(caps, t)
        local mn = MONTH_NUM[caps[1]]
        if not mn then return nil end
        local d = os.date("*t", t)
        local y = d.year
        if d.month <= mn then y = y - 1 end
        return month_window(y, mn)
    end)
end

-- "in <4-digit year>"
rule("%f[%a]in%s+(%d%d%d%d)", function(caps, t)
    local y = tonumber(caps[1])
    if not y or y < 1900 or y > 2100 then return nil end
    return year_window(y)
end)

-- "<4-digit year>" bare (lower priority: only matches if nothing else does)
rule("^(%d%d%d%d)$", function(caps, t)
    local y = tonumber(caps[1])
    if not y or y < 1900 or y > 2100 then return nil end
    return year_window(y)
end)

-- ---------------------------------------------------------------------------
-- parse(query_str [, now_epoch]) → window | nil   (see the header)
-- ---------------------------------------------------------------------------
function M.parse(query, now_epoch)
    if type(query) ~= "string" or query == "" then return nil end
    local q = query:lower()
    local t = now_epoch or math.floor(util.now_us() / 1000000)
    for _, r in ipairs(RULES) do
        -- Collect captures from the pattern.
        local caps = { q:match(r.pat) }
        -- caps[1] is non-nil when there is at least one capture that matched.
        -- For capture-less patterns, fall back to find().
        local matched = (caps[1] ~= nil) or (q:find(r.pat) ~= nil)
        if matched then
            if caps[1] == nil then caps = {} end  -- pattern had no captures
            local w = r.fn(caps, t)
            if w then return set_focus(w, t) end
        end
    end
    return nil
end

-- ---------------------------------------------------------------------------
-- proximity_boost(row_created_at_epoch, window, alpha)
-- Returns a multiplier in the range [1 - alpha/2, 1 + alpha/2], from closeness() below.
-- When the row is exactly at the window's focus                → boost = 1 + alpha*0.5
-- When the row is `reach` or more away (or after a running one) → boost = 1 - alpha*0.5
-- Default alpha = 0.2  → range [0.90, 1.10].
-- ---------------------------------------------------------------------------
function M.proximity_boost(row_epoch, window, alpha)
    if not window or not row_epoch then return 1.0 end
    alpha = alpha or 0.2
    return 1.0 + alpha * (M.closeness(row_epoch, window) - 0.5)
end

-- ---------------------------------------------------------------------------
-- closeness(epoch, window) → 0..1: how near `epoch` (seconds, fractions allowed) is to what the window
-- prefers — 1 at its focus, 0 at `reach` or more away. The ONE rule both the temporal leg and
-- proximity_boost use. A running period ends now: its focus is now in whole seconds, so anything in
-- the current second is "now" (1), and anything after the current second is outside the period (0).
-- ---------------------------------------------------------------------------
function M.closeness(epoch, window)
    local dist
    if window.running then
        if epoch >= window.focus + 1 then return 0.0 end
        dist = math.max(0, window.focus - epoch)
    else
        dist = math.abs(epoch - window.focus)
    end
    return math.max(0.0, 1.0 - dist / window.reach)
end

-- ---------------------------------------------------------------------------
-- rrf_merge(ranked_lists, k)
-- Reciprocal Rank Fusion over a table of ranked lists.
-- Each list is an array of rows that respond to row.id.
-- Returns a merged list sorted by descending RRF score; equal scores keep the order
-- the rows first appear in (the first list's order wins). RRF ties are common — a row
-- 1st in one list and 2nd in the other scores exactly what the reverse scores — and
-- the order must not come from pairs() over the ids: LuaJIT randomises string hashing
-- per process, so the same search ranked a tie differently from run to run.
-- k defaults to 60 (standard RRF constant).
-- ---------------------------------------------------------------------------
function M.rrf_merge(ranked_lists, k)
    k = k or 60
    local scores = {}   -- [id] = accumulated RRF score
    local rows_by_id = {}  -- [id] = row table (first occurrence wins)
    local order = {}    -- ids in the order they first appear
    for _, list in ipairs(ranked_lists) do
        for rank, row in ipairs(list) do
            local id = tostring(row.id)
            if not scores[id] then order[#order + 1] = id end
            scores[id]   = (scores[id] or 0) + 1.0 / (k + rank)
            if not rows_by_id[id] then rows_by_id[id] = row end
        end
    end
    -- Build sorted result.
    local result = {}
    for pos, id in ipairs(order) do
        local row = rows_by_id[id]
        -- Attach rrf_score; preserve original score for debugging.
        local merged = {}
        for key, val in pairs(row) do merged[key] = val end
        merged.rrf_score = scores[id]
        merged.score     = scores[id]  -- overwrite score with RRF value
        merged._rrf_pos  = pos
        result[#result + 1] = merged
    end
    table.sort(result, function(a, b)
        if a.rrf_score ~= b.rrf_score then return a.rrf_score > b.rrf_score end
        return a._rrf_pos < b._rrf_pos
    end)
    for _, r in ipairs(result) do r._rrf_pos = nil end
    return result
end

return M
