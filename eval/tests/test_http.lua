-- eval/tests/test_http.lua
-- luamemo.http (luasocket path) against a throwaway local HTTP server:
--   1. 200 → status is the real HTTP code (not luasocket's success flag "1")
--   2. 404 / 500 → real code, so util.check_http reports the HTTP error
--   3. POST body round-trips
--   4. max_bytes → the body cut at that size, and a 4th result saying so
--   5. connection refused → nil status + a transport error message
--   6. the non-blocking request: an IP address is connected to without asking for its name
--
-- Needs luasocket (a luamemo dependency). No DB.
-- Run: luajit eval/tests/run.lua --only http

package.path = "./?/init.lua;./?.lua;" .. package.path
require("eval.tests._isolated")   -- (only through eval/tests/run.lua: never the real settings or data)

local http = require("luamemo.http")
local util = require("luamemo.util")

local PASS, FAIL = 0, 0
local function pass(m) PASS = PASS + 1; io.write("[PASS] " .. m .. "\n") end
local function fail(m) FAIL = FAIL + 1; io.write("[FAIL] " .. m .. "\n") end
local function eq(a, b, label)
    if a == b then pass(label) else fail(label .. " — got " .. tostring(a) .. " expected " .. tostring(b)) end
end

-- Answers by path: /ok → 200, /missing → 404, /boom → 500, /echo → 200 with the request's body, /big → 100,000 bytes.
local server = require("eval.tests._harness").http_server([[
return function(req)
    if req.path == "/missing" then return 404, "no such thing"
    elseif req.path == "/boom" then return 500, "kaboom"
    elseif req.path == "/echo" then return 200, req.body
    elseif req.path == "/big" then return 200, ("z"):rep(100000) end
    return 200, "ok"
end
]])
local base = server.url
local port = tonumber(base:match(":(%d+)$"))

io.write("\n--- luamemo.http status codes (luasocket path) ---\n")

local st, body = http.request(base .. "/ok", { method = "GET", timeout_ms = 3000 })
eq(st, 200, "GET /ok → status 200 (not luasocket's success flag)")
eq(body, "ok", "GET /ok → body")

local st404, body404 = http.request(base .. "/missing", { method = "GET", timeout_ms = 3000 })
eq(st404, 404, "GET /missing → status 404")
local ok404, err404 = util.check_http(st404, body404, nil, "test")
eq(ok404, nil, "check_http flags the 404")
if err404 and err404:find("HTTP 404", 1, true) then pass("check_http error names the status")
else fail("check_http error names the status — got " .. tostring(err404)) end

local st500 = http.request(base .. "/boom", { method = "GET", timeout_ms = 3000 })
eq(st500, 500, "GET /boom → status 500")

local stp, bodyp = http.request(base .. "/echo", {
    method = "POST", body = '{"x":1}', headers = { ["Content-Type"] = "application/json" }, timeout_ms = 3000 })
eq(stp, 200, "POST /echo → status 200")
eq(bodyp, '{"x":1}', "POST /echo → body round-trips")

local stb, bodyb, _, cut = http.request(base .. "/big", { method = "GET", timeout_ms = 3000, max_bytes = 1000 })
eq(stb, 200, "GET /big with max_bytes → status 200")
eq(#(bodyb or ""), 1000, "… the body is cut at max_bytes (the rest read and dropped)")
eq(cut, true, "… and the 4th result says it was cut")

io.write("\n--- the non-blocking request's address ---\n")
-- luasocket's dns.toip asks for an address's name, and fails where the network has none: every memory written in a
-- batch through an embedder at such an address was refused, after 5 s each. (127.0.0.1 has a name everywhere, so the
-- lookup is made to fail here.)
local dns = require("socket").dns
local real_toip = dns.toip
dns.toip = function() return nil, "host not found" end
for host, label in pairs({ ["127.0.0.1"] = "an IP address", localhost = "a name" }) do
    local async = require("luamemo.async")
    local res = async.run_all({ function()
        local s, b, e = http.request_async(("http://%s:%d/echo"):format(host, port), { method = "POST", body = "hello" }, async.wait)
        return { s = s, b = b, e = e }
    end }, 5000)[1]
    eq(res.ok and res.result.s, 200, label .. " → status 200" .. (res.ok and res.result.e and " (" .. res.result.e .. ")" or ""))
    eq(res.ok and res.result.b, "hello", label .. " → the body")
end
dns.toip = real_toip

-- The order every caller relies on (http, the secrets' pinned address, the org client's list): IPv4 first.
local real_info = dns.getaddrinfo
dns.getaddrinfo = function()
    return { { addr = "2001:db8::1" }, { addr = "192.0.2.7" }, { addr = "2001:db8::2" }, { addr = "192.0.2.7" }, { addr = "192.0.2.5" } }
end
eq(table.concat(require("luamemo.netguard").resolve("some.name") or {}, " "), "192.0.2.7 192.0.2.5 2001:db8::1 2001:db8::2",
    "a name's addresses: IPv4 first, else the system's order, each once")
dns.getaddrinfo = real_info

io.write("\n--- transport failure ---\n")
server.stop()   -- its port now refuses connections
local stc, _, errc = http.request(base .. "/ok", { method = "GET", timeout_ms = 2000 })
eq(stc, nil, "closed port → nil status")
if errc and errc:find("refused", 1, true) then pass("closed port → error says 'refused'")
else fail("closed port → error says 'refused' — got " .. tostring(errc)) end

io.write(("\n=== HTTP results: %d passed, %d failed ===\n"):format(PASS, FAIL))
os.exit(FAIL > 0 and 1 or 0)
