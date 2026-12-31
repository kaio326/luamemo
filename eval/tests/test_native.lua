-- eval/tests/test_native.lua
-- luamemo.native: the library loader, the SQLite binding and the libsodium binding.
--   Loader: the search order (env override → bundled → system soname) and its errors.
--   SQLite: round trips of every value type, bound parameters only, errors carry SQLite's
--     message and never a parameter value, transactions + savepoints, the statement cache,
--     scan(), user_version, busy timeout across two connections, new files 0600, and Lua
--     FTS5 functions in a hot loop (the "bad callback" case).
--   Sodium: RFC 8032 / 7748 / 5869 known answers, AEAD round trip + tampering, kx, size checks.
-- Needs LuaJIT, libsqlite3 and libsodium. No database server.
-- Run: luajit eval/tests/run.lua --only native   (only through the runner)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("native")
local check, section, finish = T.check, T.section, T.finish

if not jit then io.write("\n[INFO] needs LuaJIT — skipping\n"); finish() end
local ffi = require("ffi")

local function hex(s) return (s:gsub(".", function(c) return ("%02x"):format(c:byte()) end)) end
local function unhex(h) return (h:gsub("%x%x", function(x) return string.char(tonumber(x, 16)) end)) end
local TMP = os.tmpname(); os.remove(TMP); os.execute("mkdir -p " .. TMP)

-- ---------------------------------------------------------------------------
section("loader", function()
io.write("\n--- loader ---\n")
local loader = require("luamemo.native.loader")
local lib, where = loader.load("sqlite3")
check("libsqlite3 loads", lib ~= nil, where)
local slib, swhere = loader.load("sodium")
check("libsodium loads", slib ~= nil, swhere)
local _, err = loader.load("nope")
check("an unknown library is an error", err and err:find("unknown library", 1, true) ~= nil, err)
-- an override that does not load → error names the variable and the packages
local out = H.sh(("MEMO_LIB_SODIUM=/nonexistent/libsodium.so luajit -e %q 2>&1"):format(
    'package.path="./?.lua;./?/init.lua;"..package.path; local l=require("luamemo.native.loader"); '
    .. 'local ok, e = l.load("sodium"); print(ok and "LOADED" or e)'))
check("a bad MEMO_LIB_SODIUM is named, with the install command", out:find("MEMO_LIB_SODIUM=/nonexistent", 1, true)
    ~= nil and out:find("apt install libsodium23", 1, true) ~= nil, out)
check("bundled copies are looked up under native/lib/<os>-<arch>/",
    loader._bundled_path(loader.LIBS.sqlite3):find("/native/lib/" .. ffi.os:lower() .. "-" .. ffi.arch .. "/libsqlite3", 1, true) ~= nil)
end)

-- ---------------------------------------------------------------------------
section("sqlite values", function()
io.write("\n--- sqlite: values ---\n")
local sqlite = require("luamemo.native.sqlite")
check("SQLite version reported", sqlite.version():match("^3%.%d+") ~= nil, sqlite.version())
local path = TMP .. "/v.db"
local db = assert(sqlite.open(path))
check("new database file is 0600", H.mode(path) == "600", H.mode(path))
check("WAL is on", db:value("PRAGMA journal_mode") == "wal", db:value("PRAGMA journal_mode"))
check("foreign keys on", db:value("PRAGMA foreign_keys") == 1)
assert(db:exec("CREATE TABLE t (id INTEGER PRIMARY KEY, i INTEGER, r REAL, s TEXT, b BLOB, n TEXT)"))
local bin = "a\0b\255\0c"
local n, id = db:run("INSERT INTO t (i, r, s, b, n) VALUES (?, ?, ?, ?, ?)",
    { 1759900000123456, 3.25, "héllo\0wörld", sqlite.blob(bin), nil, n = 5 })
check("run → changes 1, last rowid", n == 1 and id == 1, tostring(n) .. "/" .. tostring(id))
local row = db:first("SELECT * FROM t WHERE id = ?", { id })
check("µs integer round trip (> 2^31)", row.i == 1759900000123456, tostring(row.i))
check("real round trip", row.r == 3.25)
check("text with NUL + UTF-8 round trip", row.s == "héllo\0wörld")
check("blob with NUL / 0xFF round trip", row.b == bin)
check("NULL → nil", row.n == nil)
db:run("INSERT INTO t (i) VALUES (?)", { ffi.new("int64_t", 2 ^ 53) + 1 })
check("integer past 2^53 → exact decimal string", db:value("SELECT i FROM t WHERE id = 2") == "9007199254740993",
    tostring(db:value("SELECT i FROM t WHERE id = 2")))
check("booleans bind as 1/0", db:value("SELECT ? + ?", { true, false }) == 1)
check("empty text and empty blob", db:value("SELECT ?", { "" }) == "" and db:value("SELECT ?", { sqlite.blob("") }) == "")
check("value() with no row → nil", db:value("SELECT i FROM t WHERE id = 999") == nil)
local rows = db:query("SELECT id FROM t ORDER BY id")
check("query → all rows", #rows == 2 and rows[2].id == 2)
check("json functions available", db:value("SELECT json_extract(?, '$.a')", { '{"a":7}' }) == 7)
local ok_b = pcall(db.query, db, "SELECT ?", { {} })
check("binding a plain table raises", not ok_b)
local ok_n = pcall(db.query, db, "SELECT ?", { 1, 2 })
check("too many parameters raises", not ok_n)
-- a raise mid-bind must not leave the first parameter bound for the next call
pcall(db.query, db, "SELECT ? AS a, ? AS b", { "leftover", {} })
local clean = db:first("SELECT ? AS a, ? AS b", { nil, nil, n = 2 })
check("a failed bind leaves nothing behind for the next call", clean and clean.a == nil and clean.b == nil)
db:close()
end)

-- ---------------------------------------------------------------------------
section("sqlite errors", function()
io.write("\n--- sqlite: errors ---\n")
local sqlite = require("luamemo.native.sqlite")
local db = assert(sqlite.open(TMP .. "/e.db"))
assert(db:exec("CREATE TABLE u (name TEXT UNIQUE NOT NULL)"))
local _, e1 = db:query("SELEC broken")
check("syntax error carries SQLite's message", e1 and e1:find("syntax error", 1, true) ~= nil, e1)
local SECRET = "sk-test-0123456789abcdef"
db:run("INSERT INTO u (name) VALUES (?)", { SECRET })
local _, e2 = db:run("INSERT INTO u (name) VALUES (?)", { SECRET })
check("constraint error carries SQLite's message", e2 and e2:find("UNIQUE", 1, true) ~= nil, e2)
check("… and never the bound value", e2 and not e2:find(SECRET, 1, true), e2)
local _, e3 = db:query("SELECT 1; SELECT 2")
check("two statements in query() → error naming exec()", e3 and e3:find("exec()", 1, true) ~= nil, e3)
local _, e4 = db:exec("CREATE TABLE u (x)")
check("exec() errors carry SQLite's message", e4 and e4:find("already exists", 1, true) ~= nil, e4)
-- the cached statement still works after an error (reset properly)
check("statement reusable after an error", db:value("SELECT count(*) FROM u") == 1)
db:close()
local ok_c = pcall(db.query, db, "SELECT 1")
check("using a closed database raises", not ok_c)
db:close()
check("close() twice is harmless", true)
local _, eo = sqlite.open(TMP .. "/no/such/dir/x.db")
check("open in a missing directory → error with the path", eo and eo:find("no/such/dir", 1, true) ~= nil, eo)
end)

-- ---------------------------------------------------------------------------
section("sqlite transactions", function()
io.write("\n--- sqlite: transactions ---\n")
local sqlite = require("luamemo.native.sqlite")
local db = assert(sqlite.open(TMP .. "/t.db"))
assert(db:exec("CREATE TABLE k (v INTEGER)"))
local ok, a, b = db:transaction(function(d) d:run("INSERT INTO k VALUES (1)"); return "x", 2 end)
check("commit → true + fn's results", ok == true and a == "x" and b == 2)
local r, err = db:transaction(function(d) d:run("INSERT INTO k VALUES (2)"); error("boom") end)
check("raise → rolled back, nil + error", r == nil and err:find("boom", 1, true) ~= nil and
    db:value("SELECT count(*) FROM k") == 1, err)
db:transaction(function(d)
    d:run("INSERT INTO k VALUES (3)")
    local inner = d:transaction(function(d2) d2:run("INSERT INTO k VALUES (4)"); error("inner fails") end)
    check("nested failure returns nil (savepoint)", inner == nil)
    check("still inside the outer transaction", d:in_transaction())
end)
check("outer commit keeps 3, inner rolled back 4", db:value("SELECT group_concat(v) FROM (SELECT v FROM k ORDER BY v)") == "1,3",
    db:value("SELECT group_concat(v) FROM (SELECT v FROM k ORDER BY v)"))
check("user_version starts at 0", db:user_version() == 0)
db:set_user_version(17)
check("user_version set", db:user_version() == 17)
-- busy timeout: a second connection waits, then fails cleanly
local db2 = assert(sqlite.open(TMP .. "/t.db", { busy_ms = 200 }))
assert(db:exec("BEGIN IMMEDIATE"))
local r2, e2 = db2:transaction(function(d) d:run("INSERT INTO k VALUES (9)") end)
check("a second writer waits for busy_ms, then gets a clear error", r2 == nil and e2 and e2:find("locked", 1, true) ~= nil, e2)
db:exec("COMMIT")
check("… and succeeds once the lock is gone", (db2:transaction(function(d) d:run("INSERT INTO k VALUES (9)") end)) == true)
db2:close(); db:close()
end)

-- ---------------------------------------------------------------------------
section("sqlite scan + cache", function()
io.write("\n--- sqlite: scan, statement cache ---\n")
local sqlite = require("luamemo.native.sqlite")
local db = assert(sqlite.open(TMP .. "/s.db"))
assert(db:exec("CREATE TABLE v (id INTEGER PRIMARY KEY, emb BLOB)"))
local vec = ffi.new("float[4]", { 1, 2, 3, 4 })
db:transaction(function(d)
    for _ = 1, 500 do d:run("INSERT INTO v (emb) VALUES (?)", { sqlite.blob(vec, 16) }) end
end)
local sum, seen = 0, 0
local n = db:scan("SELECT id, emb FROM v WHERE id <= ?", { 300 }, function(r)
    local p, len = r:blob_ptr(1)
    local f = ffi.cast("const float*", p)
    sum = sum + f[0] + f[3]
    seen = seen + (len == 16 and 1 or 0)
end)
check("scan visits every row, blob read in place", n == 300 and seen == 300 and sum == 1500, n .. "/" .. sum)
local stopped = db:scan("SELECT id FROM v", nil, function(r) if r:int(0) == 10 then return false end end)
check("scan stops when fn returns false", stopped == 10, stopped)
for i = 1, 100 do db:value("SELECT " .. i) end   -- 100 distinct statements > cache size 64
check("statement cache stays bounded", #db.order <= 64, #db.order)
check("… and still answers", db:value("SELECT 42") == 42)
db:close()
end)

-- ---------------------------------------------------------------------------
-- A write that gives its row back (INSERT … RETURNING, how a memory is stored), read with first() or value(): the
-- statement has to run to its end, or SQLite commits it at the reset — with no error seen, and no checkpoint.
section("sqlite: a write that returns rows is run to its end", function()
io.write("\n--- sqlite: INSERT … RETURNING ---\n")
local sqlite = require("luamemo.native.sqlite")
local db = assert(sqlite.open(TMP .. "/r.db"))
assert(db:exec("CREATE TABLE p (id INTEGER PRIMARY KEY); CREATE TABLE c (id INTEGER PRIMARY KEY, "
    .. "p INTEGER REFERENCES p(id) DEFERRABLE INITIALLY DEFERRED); CREATE TABLE t (id INTEGER PRIMARY KEY, b TEXT)"))
-- a deferred foreign key is checked by the commit itself: the one step that fails is the last
for _, how in ipairs({ "first", "value", "query" }) do
    local r, err = db[how](db, "INSERT INTO c (p) VALUES (99) RETURNING id")
    check(how .. "(): a commit that fails is an error, not a row", r == nil and tostring(err):find("FOREIGN KEY", 1, true) ~= nil,
        tostring(err))
end
check("… and nothing was stored", db:value("SELECT count(*) FROM c") == 0)
local many = db:first("INSERT INTO t (b) VALUES ('one'), ('two'), ('three') RETURNING id, b")
check("first() of a write of three rows: the first row, all three stored",
    many and many.id == 1 and many.b == "one" and db:value("SELECT count(*) FROM t") == 3)
-- the automatic checkpoint (every 1,000 pages of log) folds the log back while the database stays open
local text = ("x"):rep(9000)
for _ = 1, 800 do assert(db:first("INSERT INTO t (b) VALUES (?) RETURNING id", { text })) end
local function kb(path) return math.floor((require("luamemo.util").file_size(path) or 0) / 1024) end
local main, wal = kb(TMP .. "/r.db"), kb(TMP .. "/r.db-wal")
check("800 single writes: the log was folded into the file on the way", main > 3000 and wal < 7000,
    ("file %d KB, log %d KB"):format(main, wal))
-- a read still stops at its first row
local calls = 0
assert(db:create_function("seen", 1, function(v) calls = calls + 1; return v end))
db:first("SELECT seen(id) AS id FROM t")
check("first() of a read computes one row", calls == 1, calls)
db:close()
end)

-- ---------------------------------------------------------------------------
section("sqlite fts5 lua function", function()
io.write("\n--- sqlite: FTS5 functions in Lua (JIT-safe) ---\n")
local sqlite = require("luamemo.native.sqlite")
local db = assert(sqlite.open(TMP .. "/f.db"))
assert(db:exec("CREATE VIRTUAL TABLE f USING fts5(doc, tokenize='porter unicode61')"))
db:transaction(function(d)
    for i = 1, 200 do d:run("INSERT INTO f (rowid, doc) VALUES (?, ?)", { i, ("deploy the cache number %d now"):format(i) }) end
end)
assert(db:create_fts5_function("hits", function(x)
    local n = 0
    for i = 0, x:inst_count() - 1 do local _, _, off = x:inst(i); n = n + 1 + off * 0 end
    return n
end))
check("the function sees phrase matches", db:value("SELECT hits(f) FROM f WHERE f MATCH ? AND rowid = 1", { '"deploy" "cache"' }) == 2)
-- the case that aborts LuaJIT ("bad callback") if sqlite3_step runs under a compiled trace
local okloop, err = pcall(function()
    for _ = 1, 3000 do assert(db:value("SELECT hits(f) FROM f WHERE f MATCH ? AND rowid = 7", { '"cache"' }) == 1) end
end)
check("3000 calls in a hot loop: no 'bad callback'", okloop, err)
local okscan = pcall(db.scan, db, "SELECT hits(f) FROM f WHERE f MATCH 'cache'", nil, function() end)
check("scan() refuses SQL that calls a Lua function", not okscan)
check("… but not SQL that merely contains the name inside another word",
    db:scan("SELECT 1 AS hits_count", nil, function() end) == 1)
local bad = db:value("SELECT hits(f) FROM f WHERE f MATCH 'nomatch'")
check("no match → no row", bad == nil)
assert(db:create_fts5_function("boom", function() error("x") end))
check("a raising Lua function gives NULL, not a crash", db:first("SELECT boom(f) AS v FROM f WHERE f MATCH 'cache' LIMIT 1").v == nil)
db:close()
end)

-- ---------------------------------------------------------------------------
section("sodium", function()
io.write("\n--- sodium ---\n")
local na = require("luamemo.native.sodium")
check("libsodium version ≥ 1.0.18", na.version():match("^1%.0%.%d+") ~= nil, na.version())
local pk, sk = na.sign_seed_keypair(unhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"))
check("Ed25519 seed → pk (RFC 8032 #1)", hex(pk) == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
local sig = na.sign("", sk)
check("Ed25519 sign (RFC 8032 #1)", hex(sig) == "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
check("verify ok", na.verify(sig, "", pk))
check("verify rejects a changed message", not na.verify(sig, "x", pk))
check("verify rejects a short signature", not na.verify("abc", "", pk))
local a_sk = unhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
local b_pk = unhex("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
check("X25519 base (RFC 7748)", hex(na.x25519_base(a_sk)) == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
check("X25519 shared (RFC 7748)", hex(na.x25519(a_sk, b_pk)) == "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742")
check("X25519 refuses a low-order point (all-zero result)", na.x25519(a_sk, string.rep("\0", 32)) == nil)
check("Ed25519 → X25519: sk conversion matches pk conversion",
    na.x25519_base(na.ed25519_sk_to_x25519(sk)) == na.ed25519_pk_to_x25519(pk))
local key, nonce = na.random_bytes(32), na.random_bytes(24)
local ct = na.aead_encrypt("hello federation", "hdr", nonce, key)
check("AEAD ciphertext = message + 16-byte tag", #ct == 16 + 16)
check("AEAD round trip", na.aead_decrypt(ct, "hdr", nonce, key) == "hello federation")
local flipped = ct:sub(1, 3) .. string.char((ct:byte(4) + 1) % 256) .. ct:sub(5)
local m1, e1 = na.aead_decrypt(flipped, "hdr", nonce, key)
check("AEAD rejects tampering", m1 == nil and e1 == "authentication failed")
check("AEAD rejects other additional data", na.aead_decrypt(ct, "other", nonce, key) == nil)
check("AEAD rejects a truncated ciphertext", na.aead_decrypt("short", "hdr", nonce, key) == nil)
check("AEAD with an empty message", na.aead_decrypt(na.aead_encrypt("", nil, nonce, key), nil, nonce, key) == "")
check("SHA-256('abc')", hex(na.sha256("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
do
    local text, same = ("0123456789abcdef"):rep(40) .. "end", true
    for _, size in ipairs({ 1, 7, 63, 64, 65, 1000 }) do
        local at = 1 - size
        local function piece() at = at + size; if at <= #text then return text:sub(at, at + size - 1) end end
        if na.sha256_pieces(piece) ~= na.sha256(text) then same = false end
    end
    check("SHA-256 in pieces of any size: the whole text's; no piece at all: the empty text's", same
        and na.sha256_pieces(function() end) == na.sha256(""))
end
check("HMAC-SHA256 (RFC 4231 #2)", hex(na.hmac_sha256("Jefe", "what do ya want for nothing?"))
    == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843")
check("HKDF-SHA256 (RFC 5869 #1)", hex(na.hkdf_sha256(unhex("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"),
    unhex("000102030405060708090a0b0c"), unhex("f0f1f2f3f4f5f6f7f8f9"), 42))
    == "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865")
check("HKDF-SHA256 (RFC 5869 #3: no salt, no info)", hex(na.hkdf_sha256(unhex("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"), "", "", 42))
    == "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8")
local r1, r2 = na.random_bytes(32), na.random_bytes(32)
check("random_bytes: right size, not repeating", #r1 == 32 and r1 ~= r2)
check("a wrong key size raises", not pcall(na.aead_encrypt, "m", "", nonce, "short"))
check("a wrong seed size raises", not pcall(na.sign_seed_keypair, "short"))
end)

-- ---------------------------------------------------------------------------
-- LuaJIT keeps its values' types in the spare bits of a NaN: a float or double NaN read from memory whose payload reaches
-- them is a value of another type (nil, a boolean, a string, a table), and arithmetic on some kinds crashes the process.
section("floats read from memory luamemo did not write", function()
io.write("\n--- floats ---\n")
local floats = require("luamemo.native.floats")
local vectors = require("luamemo.vectors")
-- (a union, not a float pointer cast over a uint32_t: under the JIT, accesses through pointers of different types do
-- not alias, so a read after a store through the other one can be hoisted and give the old bits — seen in a loop)
local pun = ffi.new("union { float f; uint32_t u; }")
local function bits_of(v) pun.f = v; return tonumber(pun.u) end
check("NAN is a number that is NaN, stored as a float 0x7fc00000", type(floats.NAN) == "number"
    and floats.NAN ~= floats.NAN and bits_of(floats.NAN) == 0x7fc00000, ("%08x"):format(bits_of(floats.NAN)))
local nan32 = { [0x7f800001] = true, [0x7fc00000] = true, [0xffffffff] = true, [0xffd00001] = true,
                [0x7f800000] = false, [0xff800000] = false, [0] = false, [0x80000000] = false, [0x7f7fffff] = false,
                [0xff7fffff] = false, [0x3f800000] = false }
local wrong = {}
for u, want in pairs(nan32) do
    if floats.nan32(u) ~= want then wrong[#wrong + 1] = ("nan32 %08x"):format(u) end
    local nf = want or u == 0x7f800000 or u == 0xff800000
    if floats.nonfinite32(u) ~= nf then wrong[#wrong + 1] = ("nonfinite32 %08x"):format(u) end
end
check("nan32 and nonfinite32: NaNs of both signs and any payload; infinities only non-finite; the largest finite neither",
    #wrong == 0, table.concat(wrong, ", "))
check("nan64: an infinity is not; low-word-only, high-word-only and negative payloads are; the largest finite is not",
    not floats.nan64(0, 0x7ff00000) and floats.nan64(1, 0x7ff00000) and floats.nan64(0, 0x7ff00001)
    and floats.nan64(0, 0xfffa0000) and not floats.nan64(0xffffffff, 0x7fefffff) and not floats.nan64(0, 0xfff00000))
-- every NaN class LuaJIT could misread: the 5 payload bits that reach its type tags, both signs, quiet or not
local bad = {}
local buf = ffi.new("uint32_t[64]")
for x = 0, 31 do
    for s = 0, 1 do
        local u = s * 0x80000000 + 0x7f800000 + x * 0x40000 + 1
        buf[x * 2 + s] = u
        local a = floats.from_bits(u)
        if type(a) ~= "number" or a == a then bad[#bad + 1] = ("from_bits %08x"):format(u) end
    end
end
for i = 0, 63 do
    local v = floats.get(buf, i)
    if type(v) ~= "number" or v == v then bad[#bad + 1] = ("get %d"):format(i) end
end
check("from_bits and get: all 64 NaN classes come back as a number that is NaN", #bad == 0, table.concat(bad, ", "))
check("from_bits: a finite float and an infinity are themselves", floats.from_bits(0x3fc00000) == 1.5
    and floats.from_bits(0xff800000) == -math.huge and floats.from_bits(0x00000001) == 2 ^ -149)
buf[0], buf[1] = 0x3fc00000, 0xc0000000
do
    -- (a NaN whose payload LuaJIT reads as a table, low-word-only and negative ones, then finite doubles and infinities)
    local nans = { { 0, 0xfffa0000 }, { 1, 0x7ff00000 }, { 0, 0x7ff80001 }, { 0xffffffff, 0xffffffff } }
    local all = true
    for _, w in ipairs(nans) do
        local v = floats.from_bits64(w[1], w[2])
        if type(v) ~= "number" or v == v then all = false end
    end
    check("from_bits64: NaNs of any payload come back as a number that is NaN", all)
    check("from_bits64: a finite double and an infinity are themselves (low word first)",
        floats.from_bits64(0, 0x3ff80000) == 1.5 and floats.from_bits64(1, 0x3ff00000) == 1 + 2 ^ -52
        and floats.from_bits64(0, 0xfff00000) == -math.huge and floats.from_bits64(0, 0) == 0)
end
check("get: a finite float is itself (made from the bits it read)", floats.get(buf, 0) == 1.5 and floats.get(buf, 1) == -2)
buf[0], buf[1], buf[2], buf[3] = 0x3f800000, 0x40000000, 0x7f800000, 0xffd00001
check("first_nonfinite: the first index, from the given start, nil when none (or none asked)",
    floats.first_nonfinite(buf, 0, 4) == 2 and floats.first_nonfinite(buf, 3, 1) == 3
    and floats.first_nonfinite(buf, 0, 2) == nil and floats.first_nonfinite(buf, 0, 0) == nil)

-- halves: every one of the 65,536 against the float32 it widens to, built from its bits another way (sign, the
-- exponent rebased from 15 to 127, the mantissa moved up 13 bits; a subnormal half normalised first)
local function half_as_bits(h)
    local s, e, m = math.floor(h / 0x8000) * 0x80000000, math.floor(h / 0x400) % 32, h % 0x400
    if e == 31 then return s + 0x7f800000 + m * 0x2000 end
    if e == 0 then
        if m == 0 then return s end
        local k = 0
        while m < 0x400 do m = m * 2; k = k + 1 end
        return s + (113 - k) * 0x800000 + (m - 0x400) * 0x2000
    end
    return s + (e + 112) * 0x800000 + m * 0x2000
end
local tab = floats.f16_table()
local hbad = {}
for h = 0, 65535 do
    local want = half_as_bits(h)
    local nan = floats.nan32(want)
    local v, t = floats.from_f16(h), tab[h]
    local ok
    if nan then ok = type(v) == "number" and v ~= v and bits_of(t) == 0x7fc00000
    else ok = bits_of(v) == want and bits_of(t) == want and (want ~= 0x80000000 or 1 / v < 0) end
    if floats.nonfinite16(h) ~= floats.nonfinite32(want) then ok = false end
    if not ok and #hbad < 5 then hbad[#hbad + 1] = ("%04x"):format(h) end
end
check("from_f16, f16_table, nonfinite16: all 65,536 halves exact (−0 kept, a NaN → NAN, infinities themselves)",
    #hbad == 0 and floats.f16_table() == tab and floats.from_f16(0x7bff) == 65504 and floats.from_f16(0x0001) == 2 ^ -24,
    table.concat(hbad, ", "))

-- vectors: a stored BLOB read as bits first
local function blob(...) local n = select("#", ...); return ffi.string(ffi.new("uint32_t[?]", n, ...), 4 * n) end
local okv = vectors.unpack(blob(0x3f800000, 0xbf800000, 0x00000000))
check("unpack: a finite blob → its numbers", okv and #okv == 3 and okv[1] == 1 and okv[2] == -1 and okv[3] == 0)
local refused = {}
for _, u in ipairs({ 0xffd00001, 0xffec0001, 0xffffffff, 0x7fc00000, 0x7f800000, 0xff800000 }) do
    if vectors.unpack(blob(0x3f800000, u)) ~= nil then refused[#refused + 1] = ("%08x"):format(u) end
end
check("unpack: a blob holding a NaN of any payload or an infinity → nil (no vector)", #refused == 0,
    table.concat(refused, ", "))
local q = vectors.query({ 1, 0 })
local good = blob(0x3f800000, 0x00000000)
check("cosine_ptr: a finite blob scores", math.abs(vectors.cosine_ptr(good, 8, 1, q) - 1) < 1e-12)
local scores = {}
for _, u in ipairs({ 0xffd00001, 0xffec0001, 0xffffffff, 0x7f800000 }) do
    local s = vectors.cosine_ptr(blob(0x3f800000, u), 8, 1, q)
    if s ~= 0 then scores[#scores + 1] = ("%08x → %s"):format(u, type(s)) end
end
check("cosine_ptr: a blob holding a NaN of any payload or an infinity scores 0", #scores == 0, table.concat(scores, ", "))

-- the assumption floats.lua states: SQLite gives NULL for a stored NaN REAL, so its numbers are safe
local sqlite = require("luamemo.native.sqlite")
local path = TMP .. "/nan.db"
local sdb = assert(sqlite.open(path))
assert(sdb:exec("PRAGMA journal_mode = DELETE"))          -- (the row in the main file, where it is patched)
assert(sdb:exec("CREATE TABLE t (x REAL)"))
assert(sdb:run("INSERT INTO t (x) VALUES (?)", { 1.2345678901234567, n = 1 }))
sdb:close()
local fh = assert(io.open(path, "rb")); local bytes = fh:read("*a"); fh:close()
local needle = string.char(63, 243, 192, 202, 66, 140, 89, 251)   -- 1.2345678901234567, big-endian as SQLite stores it
local at = bytes:find(needle, 1, true)
check("the REAL is found in the file", at ~= nil)
if at then
    bytes = bytes:sub(1, at - 1) .. string.char(255, 250, 0, 0, 0, 0, 0, 1) .. bytes:sub(at + 8)   -- 0xfffa…01: a "table"
    fh = assert(io.open(path, "wb")); fh:write(bytes); fh:close()
    sdb = assert(sqlite.open(path))
    local r = sdb:first("SELECT x, typeof(x) AS ty FROM t", {})
    check("a stored NaN REAL with a payload LuaJIT would misread comes back as NULL", r and r.x == nil and r.ty == "null",
        r and (type(r.x) .. "/" .. tostring(r.ty)))
    sdb:close()
end
end)

os.execute("rm -rf " .. TMP)
finish()
