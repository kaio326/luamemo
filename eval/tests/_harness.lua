-- eval/tests/_harness.lua
-- Shared helpers for eval/tests/test_*.lua (not a test file itself — the suite
-- runs test_*.lua only). Load with:
--   local H = require("eval.tests._harness")
--   local T = H.new("Federation client")          -- the results line's label
--   local check, section = T.check, T.section     -- … T.finish() at the end

require("eval.tests._isolated")   -- (only through eval/tests/run.lua: never the real settings or data)

local H = {}

--- Result counting. check / pass / fail print [PASS] / [FAIL] lines (the suite
--- counts those); section runs a block under pcall so a crash fails that block
--- instead of the run; finish prints the totals and exits 0 / 1.
function H.new(label)
    local T = { passed = 0, failed = 0 }
    function T.pass(m) T.passed = T.passed + 1; io.write("[PASS] " .. m .. "\n") end
    function T.fail(m) T.failed = T.failed + 1; io.write("[FAIL] " .. m .. "\n") end
    function T.check(name, cond, detail)
        if cond then T.pass(name) else T.fail(name .. (detail and (" — " .. tostring(detail)) or "")) end
    end
    -- `after` (optional) runs when the block ends, crashed or not: put back what the block stubbed.
    -- After each section its lines are flushed: the log is a file, fully buffered, so a process that dies (a signal)
    -- would lose up to a buffer of lines and seem to have died sections earlier than it did.
    function T.section(name, fn, after)
        local ok, err = pcall(fn)
        if not ok then T.fail(name .. " crashed: " .. tostring(err)) end
        if after then pcall(after) end
        io.flush()
    end
    function T.finish()
        io.write(("\n=== %s results: %d passed, %d failed ===\n"):format(label, T.passed, T.failed))
        os.exit(T.failed > 0 and 1 or 0)
    end
    return T
end

-- pcall's results kept whole (a nil in the middle of them does not cut them short), and given back — or raised again
local function packed(ok, ...) return { ok = ok, n = select("#", ...), ... } end
local function unpacked(res)
    if not res.ok then error(res[1], 0) end
    return unpack(res, 1, res.n)
end

--- Run fn(...) with luamemo's clock `delta_us` microseconds in the past (util.now_us), then put the clock back — also
--- when fn raises (the error is raised again after) → fn's results.
function H.at_age(delta_us, fn, ...)
    local util = require("luamemo.util")
    local real = util.now_us
    return H.with(util, "now_us", function() return real() - delta_us end, fn, ...)
end

--- Run fn(...) with tbl[key] replaced by `stub`, then put the original back — also when fn raises (the error is
--- raised again after) → fn's results. For a stub of a module function, a config value, a clock.
function H.with(tbl, key, stub, fn, ...)
    local real = tbl[key]
    tbl[key] = stub
    local res = packed(pcall(fn, ...))
    tbl[key] = real
    return unpacked(res)
end

--- Run fn(...) and note every text luamemo has embedded for it → the texts, fn's results.
function H.embedding(fn, ...)
    local embed, texts = require("luamemo.embed"), {}
    local real = embed.embed
    local res = packed(true, H.with(embed, "embed", function(text, ...)
        texts[#texts + 1] = text
        return real(text, ...)
    end, fn, ...))
    return texts, unpack(res, 1, res.n)
end

--- Run fn(...) and count the processes it starts (io.popen, os.execute) → how many, fn's results.
function H.processes(fn, ...)
    local n = 0
    local function counted(real) return function(...) n = n + 1; return real(...) end end
    local res = packed(true, H.with(io, "popen", counted(io.popen), H.with, os, "execute", counted(os.execute), fn, ...))
    return n, unpack(res, 1, res.n)
end

--- Run fn(...) with tbl[key] (a function of luamemo.db taking the SQL first: run, first, value, query …) replaced so that
--- a statement containing `fragment` (plain text; "" is every statement) goes to `handler(real, sql, ...)` — what it
--- returns is the statement's result: `nil, "why"` to make it fail, `real(sql, ...)` after a side effect to count it or
--- to race it — and every other statement to the original. The original is put back after, also when fn raises
--- → fn's results.
function H.on_sql(tbl, key, fragment, handler, fn, ...)
    local real = tbl[key]
    return H.with(tbl, key, function(sql, ...)
        if tostring(sql):find(fragment, 1, true) then return handler(real, sql, ...) end
        return real(sql, ...)
    end, fn, ...)
end

--- Run fn(...) with the statements of luamemo.db's `key` function (run, query, …) that contain `fragment` failing ("boom")
--- and what fn writes to io.stderr kept → fn's first result, the lines written to stderr (one entry per write).
function H.failing_sql(key, fragment, fn, ...)
    local db, lines, res = require("luamemo.db"), {}, nil
    local args = { ... }
    H.with(io, "stderr", { write = function(_, ...) lines[#lines + 1] = table.concat({ ... }) end }, function()
        res = H.on_sql(db, key, fragment, function() return nil, "boom" end, fn, unpack(args))
    end)
    return res, lines
end

--- Run fn(...) with a trigger in place that makes a statement fail, then drop it — also when fn raises (the error is
--- raised again after) → fn's results. `body` is the trigger from its timing on: "BEFORE DELETE ON lm_memories BEGIN
--- SELECT RAISE(ABORT, 'no'); END". Temporary (this connection only) unless `shared` is true, for a test that runs
--- another process on the same database.
function H.with_trigger(name, body, fn, shared, ...)
    local db = require("luamemo.db")
    assert(db.run(("CREATE %sTRIGGER %s %s"):format(shared and "" or "TEMP ", name, body)))
    local res = packed(pcall(fn, ...))
    db.run("DROP TRIGGER IF EXISTS " .. name)
    return unpacked(res)
end

--- Are two values equal, tables by content (key order does not matter)? For metadata read back from the database.
function H.same(a, b) return require("luamemo.util").same_value(a, b) end

--- How many times `needle` occurs in `s`, taken literally (a chat marker's `|`, `.` or `-` is no pattern).
function H.count_of(s, needle)
    local n = 0
    for _ in tostring(s):gmatch((needle:gsub("%p", "%%%0"))) do n = n + 1 end
    return n
end

--- Hold an flock(2) on `path` from a process of its own for up to `seconds`, as a running `memo maintain` holds its
--- lock → release(), held. release() ends that process (the kernel then drops the lock: nothing is cleaned up after
--- it); held says whether the lock was taken.
function H.hold_flock(path, seconds)
    local script, ready = os.tmpname(), os.tmpname()
    os.remove(ready)
    local f = assert(io.open(script, "w"))
    f:write(([[
local ffi = require("ffi")
ffi.cdef("int open(const char *path, int flags, ...); int flock(int fd, int operation); unsigned int sleep(unsigned int seconds);")
local f = assert(io.open(%q, "a")); f:close()
assert(ffi.C.flock(ffi.C.open(%q, 2), 6) == 0)
local r = assert(io.open(%q, "w")); r:write("1"); r:close()
ffi.C.sleep(%d)
]]):format(path, path, ready, seconds or 30))
    f:close()
    local out = H.sh(("%s %q >/dev/null 2>&1 & echo \"PID=$!\""):format(H.lua_bin(), script))
    local pid = tonumber(out:match("PID=(%d+)"))
    for _ = 1, 50 do
        if H.slurp(ready) then break end
        os.execute("sleep 0.1")
    end
    local held = H.slurp(ready) ~= nil
    return function()
        if pid then
            os.execute("kill " .. pid .. " 2>/dev/null")
            for _ = 1, 50 do   -- (the lock is let go when the process is gone: wait for that, not for the signal)
                if os.execute("kill -0 " .. pid .. " 2>/dev/null") ~= 0 then break end
                os.execute("sleep 0.1")
            end
        end
        os.remove(script); os.remove(ready)
    end, held
end

--- Run a shell command → output (stderr included, trailing whitespace trimmed), exit code.
function H.sh(cmd)
    local p = io.popen(cmd .. " 2>&1; echo \"@@EXIT=$?\"")
    local out = p:read("*a"); p:close()
    local code = tonumber(out:match("@@EXIT=(%d+)%s*$"))
    return (out:gsub("@@EXIT=%d+%s*$", ""):gsub("%s+$", "")), code
end

--- A library planted at so_path (its folder must exist) whose constructor writes LOADED into the working directory
--- when anything dlopens it — the check that a loader never opened a library it must not; extra_c: more C in it (a
--- symbol the loader asks for). Without a C compiler, so_path is a file that is not a library. → built (a real
--- library), was_loaded(dir) → whether dir/LOADED exists (removed, so one plant serves several checks)
local planted = 0
function H.planted_library(so_path, extra_c)
    planted = planted + 1
    local src = H.tmp_path(("planted_%d.c"):format(planted))
    H.write_file(src, '#include <stdio.h>\n__attribute__((constructor)) static void init(void) { '
        .. 'FILE *f = fopen("LOADED", "w"); if (f) fclose(f); }\n' .. (extra_c or ""))
    local q = require("luamemo.util").shell_quote
    local built = (H.sh("command -v cc")) ~= ""
        and select(2, H.sh(("cc -shared -fPIC -o %s %s"):format(q(so_path), q(src)))) == 0
    if not built then H.write_file(so_path, "not a library") end
    return built, function(dir)
        local f = io.open(dir .. "/LOADED")
        if not f then return false end
        f:close(); os.remove(dir .. "/LOADED")
        return true
    end
end

--- Write `text` to `path` (the file is replaced) → true. A failure raises: a test fixture that was not written is a broken test.
function H.write_file(path, text)
    local f = assert(io.open(path, "w"))
    f:write(text); f:close()
    return true
end

--- Write root/rel, making its directories.
function H.put(root, rel, text)
    local path = root .. "/" .. rel
    os.execute(("mkdir -p %q"):format(path:match("^(.*)/")))
    return H.write_file(path, text)
end

--- A new directory of the run holding just `files` ({ [rel] = text }; none: empty) → its path.
function H.project(name, files)
    local util, root = require("luamemo.util"), H.tmp_path(name)
    local q = util.shell_quote(root)
    assert(util.exec_ok(os.execute(("rm -rf %s && mkdir -p %s"):format(q, q))))
    for rel, text in pairs(files or {}) do H.put(root, rel, text) end
    return root
end

--- Run fn(...) with luamemo's clock moved on by `ahead` seconds (a file changed under 2 s ago has no stamp in the code map
--- yet), noting the files under `dir` it opens → their relative paths (sorted, each once; not `.git`, which the walker only
--- looks for), fn's results.
function H.opened_under(dir, ahead, fn, ...)
    local util, args = require("luamemo.util"), packed(true, ...)
    local opened, real_now, real_open = {}, util.now_us, io.open
    local res = packed(true, H.with(util, "now_us", function() return real_now() + ahead * 1000000 end, H.with, io, "open",
        function(p, ...)
            local rel = type(p) == "string" and p:sub(1, #dir + 1) == dir .. "/" and p:sub(#dir + 2)
            if rel and rel ~= ".git/." and not opened[rel] then opened[#opened + 1], opened[rel] = rel, true end
            return real_open(p, ...)
        end, fn, unpack(args, 1, args.n)))
    table.sort(opened)
    return opened, unpacked(res)
end

--- Little-endian u64 of a Lua number (or of a uint64_t cdata) as 8 bytes: a safetensors file's header length.
function H.u64(v)
    local ffi = require("luamemo.native.loader").ffi
    return ffi.string(ffi.cast("const char *", ffi.new("uint64_t[1]", v)), 8)
end

--- A safetensors file's bytes: the header (a table, encoded; or a string, written as is), its length before it, and
--- the data after it. Hostile files are made by passing a string header or data that doesn't match it.
function H.safetensors(header, data)
    local h = type(header) == "string" and header or require("luamemo.json").encode(header)
    return require("eval.nn.safetensors_write").raw(h, data)
end

--- A GGUF file's bytes (luamemo.nn.gguf; plan Phase 6.3): eval/nn/gguf_write.lua, whose header describes spec.
function H.gguf(spec)
    return require("eval.nn.gguf_write").bytes(spec)
end

--- spec written as a GGUF file of its own (numbered, in the test's temp dir) → the file opened by luamemo.nn.gguf
--- (asserted), its path.
local gguf_files = 0
function H.gguf_open(spec)
    local dir = H.tmp_path("gguf_open")
    if gguf_files == 0 then assert(os.execute("mkdir -p " .. require("luamemo.util").shell_quote(dir))) end
    gguf_files = gguf_files + 1
    local p = ("%s/%03d.gguf"):format(dir, gguf_files)
    H.write_file(p, H.gguf(spec))
    return assert(require("luamemo.nn.gguf").open(p)), p
end

--- A Model2Vec folder written at test time (luamemo.embedders.static): an 8-token BERT vocabulary (H.STATIC.VOCAB,
--- ids 0..7) whose rows are known — row i is H.STATIC.row(i) = { i, 2i, -i, 1 } (H.STATIC.DIM = 4) — so every vector
--- can be worked out by hand. opts.tensors: { name = { dtype, rows, dim, shape?, value?, bits? } } instead of the one
--- F32 "embeddings" table (dtype F32, F16 or I8 — another is written as zero bytes; value(r, c): the value at row r,
--- column c (0-based) instead of H.STATIC.row's — an I8 "scales" companion is { dtype = "F32", rows = 8, dim = 1,
--- shape = { 8 }, value = … }; bits: { [row id] = the uint32 (F32) or uint16 (F16) bits every value of that row is
--- written as }: a NaN of any payload; bits_at: { { row, col, bits }, … }: one value each); opts.vocab: another token
--- list;
--- opts.wordpiece: true also writes tokenizer.wordpiece (luamemo.nn.wordpiece.compact), "only" writes it instead of
--- tokenizer.json; opts.config: config.json's table (default normalize = true), false for none. → dir
H.STATIC = { VOCAB = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "memory", "store", "##s" }, DIM = 4,
             row = function(id) return { id, 2 * id, -id, 1 } end }
function H.static_model(dir, opts)
    opts = opts or {}
    local ffi, json = require("luamemo.native.loader").ffi, require("luamemo.json")
    local S = H.STATIC
    assert(os.execute("mkdir -p " .. require("luamemo.util").shell_quote(dir)))
    local tensors = opts.tensors or { embeddings = { dtype = "F32", rows = #S.VOCAB, dim = S.DIM } }
    local names, written = {}, {}
    for tname in pairs(tensors) do names[#names + 1] = tname end
    table.sort(names)   -- (the file's order: by name, the same bytes every run)
    for _, tname in ipairs(names) do
        local t = tensors[tname]
        local n = t.rows * t.dim
        local width = t.dtype == "F32" and 4 or t.dtype == "I8" and 1 or 2
        local buf = ffi.new("uint8_t[?]", n * width)
        local value = t.value or function(r, c) return S.row(r)[c + 1] or 0 end
        -- (each dtype written through its own view only: never a store through one type read back through another)
        if t.dtype == "F32" then
            local f = ffi.cast("float *", buf)
            for r = 0, t.rows - 1 do for c = 0, t.dim - 1 do f[r * t.dim + c] = value(r, c) end end
        elseif t.dtype == "F16" then
            -- (the rows' values are small whole numbers: exact as halves)
            local to_half = require("luamemo.nn.kernels_pure").f32_to_f16
            local h = ffi.cast("uint16_t *", buf)
            for r = 0, t.rows - 1 do for c = 0, t.dim - 1 do h[r * t.dim + c] = to_half(value(r, c)) end end
        elseif t.dtype == "I8" then
            local q = ffi.cast("int8_t *", buf)
            for r = 0, t.rows - 1 do for c = 0, t.dim - 1 do q[r * t.dim + c] = value(r, c) end end
        end
        -- (bits = { [row] = b }: every value of the row; bits_at = { { row, col, b }, … }: one value)
        if (t.bits or t.bits_at) and (t.dtype == "F32" or t.dtype == "F16") then
            local u = ffi.cast(t.dtype == "F32" and "uint32_t *" or "uint16_t *", buf)
            for r, b in pairs(t.bits or {}) do for c = 0, t.dim - 1 do u[r * t.dim + c] = b end end
            for _, e in ipairs(t.bits_at or {}) do u[e[1] * t.dim + e[2]] = e[3] end
        end
        written[#written + 1] = { name = tname, dtype = t.dtype, shape = t.shape or { t.rows, t.dim },
            bytes = ffi.string(buf, n * width) }
    end
    H.write_file(dir .. "/model.safetensors", require("eval.nn.safetensors_write").bytes(written))
    local vocab = {}
    for i, t in ipairs(opts.vocab or S.VOCAB) do vocab[t] = i - 1 end
    local added = {}
    for _, s in ipairs({ "[PAD]", "[UNK]", "[CLS]", "[SEP]" }) do
        added[#added + 1] = { content = s, normalized = false, lstrip = false, rstrip = false, single_word = false }
    end
    H.write_file(dir .. "/tokenizer.json", json.encode({
        normalizer = { type = "BertNormalizer", clean_text = true, handle_chinese_chars = true, lowercase = true },
        pre_tokenizer = { type = "BertPreTokenizer" },
        model = { type = "WordPiece", vocab = vocab, unk_token = "[UNK]", continuing_subword_prefix = "##",
            max_input_chars_per_word = 100 },
        added_tokens = added }))
    if opts.wordpiece then   -- (its compact form too; "only": without the tokenizer.json)
        local wp = require("luamemo.nn.wordpiece")
        H.write_file(dir .. "/tokenizer.wordpiece", assert(wp.compact(assert(wp.load(dir .. "/tokenizer.json")))))
        if opts.wordpiece == "only" then os.remove(dir .. "/tokenizer.json") end
    end
    if opts.config ~= false then H.write_file(dir .. "/config.json", json.encode(opts.config or { normalize = true })) end
    return dir
end

--- A file's SHA-256 (hex, lower case) from libsodium directly: the tests' expected sums, not fetch.sha256_file (the
--- function under test).
function H.sha256_file(path)
    local util = require("luamemo.util")
    return util.to_hex(require("luamemo.native.sodium").sha256(assert(util.read_file(path)))):lower()
end

--- A listed model for tests, "tiny-model": the files of `model_dir` (H.static_model) pinned by size and SHA-256
--- (libsodium's, not the function under test), published in a file:// models release at `release_root` under their
--- asset names (models.asset_name). → entry, repo_url ("file://" .. release_root), publish(entry) (copies the files
--- there again — after a test removed or replaced them)
function H.models_fixture(model_dir, release_root)
    local util, models = require("luamemo.util"), require("luamemo.models")
    local dl = release_root .. "/releases/download/" .. models.RELEASE
    assert(util.exec_ok(os.execute("mkdir -p " .. util.shell_quote(dl))))
    local entry = { name = "tiny-model", kind = "static", dim = H.STATIC.DIM, source = "https://example.invalid/tiny",
        revision = ("ab12cd3"):rep(5) .. "abcde", licence = "MIT", notice = "tiny-model notice\n", files = {} }
    for _, name in ipairs({ "model.safetensors", "tokenizer.json", "config.json" }) do
        local path = model_dir .. "/" .. name
        entry.files[#entry.files + 1] = { name = name, size = util.file_size(path), sha256 = H.sha256_file(path) }
    end
    local function publish(e)
        for _, f in ipairs(e.files) do
            assert(util.exec_ok(os.execute(("cp %s %s"):format(util.shell_quote(model_dir .. "/" .. f.name),
                util.shell_quote(dl .. "/" .. models.asset_name(e, f))))))
        end
    end
    publish(entry)
    return entry, "file://" .. release_root, publish
end

-- What a release holds, as another process sees it: LUA_INIT runs `file` first in every luajit of that command. The
-- checksums a release's tag has filled in (the ready-built archives', the eval kit's) are `sums` (Lua text) and none, or
-- none at all, as in a checkout: a test gives the same on the tag, and never asks GitHub. And `patch`, Lua text, changes
-- `module` (m) when it loads. → the shell assignment LUA_INIT='@file', for an env prefix
local function release_init(file, sums, module, patch)
    H.write_file(file, ([[
package.preload["luamemo.native.prebuilt_sums"] = function() return %s end
package.preload["luamemo.evalkit"] = function() return {} end
local real_require, patched = require, false
function require(name)
    local m = real_require(name)
    if name == %q and not patched then
        patched = true
        %s
    end
    return m
end
]]):format(sums or "{}", module, patch))
    return "LUA_INIT=" .. require("luamemo.util").shell_quote("@" .. file)
end

--- A models release as another process sees it (memo model install, calibrate's offer, eval/release/model_assets.lua):
--- luamemo.models gets `entry` in its list and `repo_url` (a file:// folder) as its release; opts.default: `entry` is
--- also the static model picked for any machine (models.pick_static: what calibrate offers, what memo model install
--- installs unnamed). Nothing is ready-built there: if something were, calibrate would offer the GGUF runtime before the
--- model.
--- → the shell assignment LUA_INIT='@file'
function H.models_release(file, entry, repo_url, opts)
    return release_init(file, nil, "luamemo.models", ([[
local e = real_require("luamemo.json").decode(%q)
m.REPO_URL = %q
m.LIST[#m.LIST + 1] = e
if %s then m.pick_static = function() return e.name end end]])
        :format(require("luamemo.json").encode(entry), repo_url, tostring(opts and opts.default == true)))
end

--- A release's ready-built archives as another process sees them (memo nn, memo gguf): `sums` is Lua text, what its
--- luamemo/native/prebuilt_sums.lua returns (none, as in a checkout, when nil), `repo_url` a file:// folder.
--- → the shell assignment LUA_INIT='@file'
function H.prebuilt_release(file, sums, repo_url)
    return release_init(file, sums, "luamemo.native.prebuilt", ("m.REPO_URL = %q"):format(repo_url or "file:///no-release"))
end

--- A new empty folder on another filesystem than the temporary files' (Linux's /dev/shm), for what has to work across
--- two: a rename fails there → its path (the caller removes it) | nil, where there is none a library can be loaded from
--- (Docker mounts its /dev/shm noexec)
function H.other_disk()
    local function device(dir) return (H.sh(("stat -c %%d %s 2>/dev/null"):format(dir))) end
    local here = device('"$(dirname "$(mktemp -u)")"')
    if here == "" or device("/dev/shm") == "" or device("/dev/shm") == here then return nil end
    local dir = (H.sh("mktemp -d /dev/shm/luamemo-tests.XXXXXX 2>/dev/null"))
    if dir == "" then return nil end
    local script = dir .. "/runs"
    H.write_file(script, "#!/bin/sh\necho yes\n")
    local runs = H.sh(("chmod +x %s && %s"):format(script, script)) == "yes"
    os.remove(script)
    if not runs then os.remove(dir); return nil end
    return dir
end

--- The directory of the Lua interpreter the tests run under (a narrowed PATH must still find it) — "/usr/bin" when unknown.
function H.lua_dir()
    return (H.sh("command -v " .. H.lua_bin())):match("^(.*)/[^/]+$") or "/usr/bin"
end

function H.slurp(path)
    local f = io.open(path, "rb")
    if not f then return nil end
    local s = f:read("*a"); f:close()
    return s
end

--- Octal permission bits of what a path names ("600"; a link is followed): luamemo.util.mode, the one definition.
function H.mode(path)
    return require("luamemo.util").mode(path)
end

-- The platform's tools differ: GNU (Linux) or BSD (macOS).
local BSD = (H.sh("uname -s")) == "Darwin"

--- "timeout N " to put before a command — GNU timeout, or Homebrew's gtimeout on macOS;
--- "" when neither is installed (the command then runs with no limit).
local _timeout
function H.timeout(secs)
    if _timeout == nil then _timeout = (H.sh("command -v timeout || command -v gtimeout")):match("[^\n]+") or false end
    return _timeout and ("%s %d "):format(_timeout, secs) or ""
end

--- The system part of a test's narrowed PATH: /usr/bin:/bin, and where jq lives when it is
--- elsewhere (Homebrew on macOS: /opt/homebrew/bin) — memo and the hooks need it.
function H.sys_path()
    local p = "/usr/bin:/bin"
    local jq_dir = (H.sh("command -v jq")):match("^(/.*)/[^/]+$")
    if jq_dir and jq_dir ~= "/usr/bin" and jq_dir ~= "/bin" then p = p .. ":" .. jq_dir end
    return p
end

--- A shell command that runs `cmd` (a shell command line) on a pseudo-terminal, its input
--- from this one's stdin: util-linux script -qec on Linux, BSD script -q on macOS.
function H.pty(cmd)
    local q = require("luamemo.util").shell_quote
    if BSD then return ("script -q /dev/null sh -c %s"):format(q(cmd)) end
    return ("script -qec %s /dev/null"):format(q(cmd))
end

--- cmd on a terminal (H.pty) answered the way a person answers: `answers` (e.g. "y\nn\n") are typed only once `prompt`
--- (plain text) is on the screen. Answers piped in from the start sit in the terminal's input before the command
--- asks — anything it starts first that reads stdin can take them (seen on macOS: calibrate's offer then read
--- the next answer, not the "y" meant for it). Waits at most `wait_s` seconds (default 120) for the prompt; without
--- it the answers are typed anyway (the test then sees what the command did). prompt nil: typed at once.
--- The input stays open until the command has ended (at most 120 s): macOS's script queues what it reads but writes
--- the end of its input straight to the terminal, so a pipe closed right after the answers could put ^D before the
--- "y" (seen in CI, 2026-12-24). Every test that answers a terminal goes through here. → output, the command's exit code
function H.pty_answer(cmd, prompt, answers, wait_s)
    local q = require("luamemo.util").shell_quote
    local screen, ended = os.tmpname(), os.tmpname()
    local function wait(test, seconds)
        return ("n=0; until %s; do n=$((n+1)); [ $n -gt %d ] && break; sleep 0.2; done; ")
            :format(test, math.floor(seconds * 5))
    end
    local typist = (prompt and wait(("grep -qF -- %s %s 2>/dev/null"):format(q(prompt), q(screen)), wait_s or 120) or "")
        .. ("printf %%s %s; "):format(q(answers)) .. wait(("[ -s %s ]"):format(q(ended)), 120)
    local child = ("( %s\n); c=$?; echo $c > %s; exit $c"):format(cmd, q(ended))
    local out, code = H.sh(("{ %s } | %s | tee %s"):format(typist, H.pty(child), q(screen)))
    code = tonumber(H.slurp(ended)) or code   -- (the pipeline's own code is tee's)
    os.remove(screen); os.remove(ended)
    return out, code
end

--- A project's .luamemorc a test wrote by hand is used only once trusted (luamemo uses
--- one memo wrote or its user trusted): trust it as it is, as `memo config trust` would
--- — in this process's trust list (XDG_CONFIG_HOME, or MEMO_FEDERATION_DIR when given).
--- Write the file, then call this; → path.
function H.trust_rc(path, federation_dir)
    local settings = require("luamemo.settings")
    if federation_dir then
        local tf = federation_dir .. "/trusted_rc"
        local saved = settings.trust_file
        settings.trust_file = function() return tf end
        local ok, err = settings.trust(path)
        settings.trust_file = saved
        assert(ok, err)
    else
        assert(settings.trust(path))
    end
    return path
end

--- The interpreter running this test (arg[-1] …), for child processes.
function H.lua_bin(default)
    local bin = default or "luajit"
    if arg then local i = -1; while arg[i - 1] do i = i - 1 end; bin = arg[i] or bin end
    return bin
end

-- The process behind H.http_server: arg[1] is the path its files start with; the test's own part, which returns its
-- function, goes between the two. It answers one request at a time and ends at /stop, or when none came for five minutes.
local HTTP_SERVER_HEAD = [[
local socket, json = require("socket"), require("luamemo.json")
local out = assert(io.open(arg[1] .. ".log", "a"))
local function log(line) out:write(line, "\n"); out:flush() end
local handler = (function()
]]
local HTTP_SERVER_TAIL = [[

end)()
local srv = assert(socket.bind("127.0.0.1", 0))
local _, port = srv:getsockname()
local p = assert(io.open(arg[1] .. ".new", "w")); p:write(port); p:close()
os.rename(arg[1] .. ".new", arg[1] .. ".port")   -- (never read half written)
srv:settimeout(300)
while true do
    local c = srv:accept()
    if not c then break end
    c:settimeout(5)
    local req = { path = (c:receive("*l") or ""):match("^%u+ (%S+)") or "/", headers = {} }
    while true do
        local h = c:receive("*l")
        if not h or h == "" then break end
        local name, value = h:match("^([^:]+):%s*(.-)%s*$")
        if name then req.headers[name:lower()] = value end
    end
    local len = tonumber(req.headers["content-length"]) or 0
    req.body = len > 0 and c:receive(len) or ""
    local status, body = 200, ""
    if req.path ~= "/stop" then status, body = handler(req) end
    c:send(("HTTP/1.1 %d X\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s"):format(status, #body, body)); c:close()
    if req.path == "/stop" then break end
end
]]
--- A web server of the test's own on 127.0.0.1, in another process. handler: Lua source that returns
--- function(req) → status, body, with req = { path, headers (names in lower case), body }; it has json, and log(line).
--- → { url = "http://127.0.0.1:PORT", log() → the lines logged so far, stop() → ended, its port closed, files removed }.
function H.http_server(handler)
    local util, socket = require("luamemo.util"), require("socket")
    local base = os.tmpname()
    H.write_file(base .. ".lua", HTTP_SERVER_HEAD .. handler .. HTTP_SERVER_TAIL)
    os.execute(("LUA_PATH=%s %s %s %s >/dev/null 2>%s &"):format(util.shell_quote(H.repo_lua_path((H.sh("pwd")))),
        util.shell_quote(H.lua_bin()), util.shell_quote(base .. ".lua"), util.shell_quote(base),
        util.shell_quote(base .. ".err")))
    local port
    for _ = 1, 200 do
        port = H.slurp(base .. ".port")
        if port then break end
        socket.sleep(0.05)
    end
    if not port then error("the test's web server did not start: " .. tostring(H.slurp(base .. ".err")), 2) end
    local function open() return (socket.connect("127.0.0.1", tonumber(port))) end
    return {
        url = "http://127.0.0.1:" .. port,
        log = function() return H.slurp(base .. ".log") or "" end,
        stop = function()
            local c = open()
            if c then c:settimeout(5); c:send("GET /stop HTTP/1.1\r\n\r\n"); c:receive("*a"); c:close() end
            for _ = 1, 100 do
                c = open()
                if not c then break end
                c:close(); socket.sleep(0.02)
            end
            for _, sfx in ipairs({ "", ".lua", ".port", ".log", ".err" }) do os.remove(base .. sfx) end
        end,
    }
end

--- A value from .luamemorc text: the last `KEY=…` line, single quotes removed
--- (memo writes 'value' with '\'' escapes; legacy unquoted lines read as-is).
function H.rc_get(text, key)
    local v
    for line in (tostring(text or "") .. "\n"):gmatch("([^\n]*)\n") do
        local val = line:match("^" .. key .. "=(.*)$")
        if val then v = val end
    end
    if v and #v >= 2 and v:sub(1, 1) == "'" and v:sub(-1) == "'" then
        v = v:sub(2, -2):gsub("'\\''", "'")
    end
    return v
end

-- ---------------------------------------------------------------------------
-- Throwaway databases: SQLite files in the run's temporary directory
-- (MEMO_TEST_TMP, set by run.lua; else next to MEMO_DB).
-- ---------------------------------------------------------------------------
local _dbs = {}

local function tmp_dir()
    local t = os.getenv("MEMO_TEST_TMP")
    if t and t ~= "" then return t .. "/db" end
    local d = tostring(os.getenv("MEMO_DB") or ""):match("^(.*)/[^/]+$")
    return d or "/tmp"
end

--- Path of throwaway database `name`.
function H.db_path(name)
    return tmp_dir() .. "/" .. name .. ".db"
end

--- Path of a throwaway file or directory `name` next to the throwaway databases (the run's temporary directory, so a
--- crashed test leaves its leftovers where the runner cleans up). The caller removes it.
function H.tmp_path(name)
    return tmp_dir() .. "/" .. name
end

--- luamemo.setup for the run's database with the hash embedder (no model, no probe) and the preference companions off,
--- `base` (a test file's own defaults) and then `extra` on top. luamemo.setup merges onto the config before it, so a
--- test that changes a setting names it back; the embedder's model is the one thing that is cleared each time.
function H.setup(extra, base)
    local lm = require("luamemo")
    local cfg = { db = assert(os.getenv("MEMO_DB"), "run it with eval/tests/run.lua (MEMO_DB)"), embedder_local = "hash",
                  embed_dim = 384, skip_embed_probe = true, patterns_enabled = false }
    for _, layer in ipairs({ base or {}, extra or {} }) do
        for k, v in pairs(layer) do cfg[k] = v end
    end
    if type(lm.config) == "table" then lm.config.embedder_model = nil end
    lm.setup(cfg)
end

--- A query's first value as a number — `SELECT count(*) …`. A statement that fails raises (a check "== 0" must not
--- pass because the question could not be asked); no row at all is 0, so ask for a count, not for a column.
function H.count(sql, ...)
    local v, err = require("luamemo.db").value(sql, ...)
    if err then error("H.count: " .. tostring(err), 2) end
    return tonumber(v) or 0
end

--- How many rows of a scope the fold has archived (hidden, waiting for their review), and how many are still visible
--- at a tier (never folded, or given back).
function H.folded(scope)
    return H.count("SELECT count(*) FROM lm_memories WHERE scope = ? AND json_type(metadata, '$.lm_fold') IS NOT NULL", scope)
end
function H.visible(scope)
    return H.count("SELECT count(*) FROM lm_memories WHERE scope = ? AND tier >= 1 AND json_type(metadata, '$.lm_fold') IS NULL", scope)
end

--- Write `n` titled memories in `scope` that say different things and that nobody has confirmed → their ids (a write that
--- fails raises). opts: title, body (prefixes), importance. For the promotion gate, 2 * probes.MIN_GATE + 4 fills its probes.
-- (each filler says something of its own: four words picked by its number from these — fillers that differed only
-- by a number were one memory to hash at its measured 0.90, and every write after the first recorded a miss)
local FILLER_WORDS = { "harbor", "violet", "granite", "lantern", "meadow", "copper", "falcon", "orchard", "glacier",
    "saddle", "thimble", "quarry", "nectar", "basalt", "willow", "ember", "pylon", "cobalt", "juniper", "marble",
    "tundra", "beacon", "walnut", "cascade", "fjord", "hazel", "ivory", "kettle", "mosaic", "nimbus", "opal", "pebble",
    "quartz", "rafter", "sorrel", "tinder", "umber", "vellum", "wicker", "zephyr", "anvil", "bramble", "cedar" }
function H.filler_memories(scope, n, opts)
    opts = opts or {}
    local ids = {}
    local taken = {}   -- the word sets given so far: a new one shares at most two words with each (hash is a bag of words)
    for i = 1, n do
        -- (draws of a Park–Miller sequence seeded by the number, until the four words are new enough — steps of the
        -- number repeated every 43 fillers, and digits of it would share three words with the next one)
        local words, x = {}, (i * 7919) % 2147483647
        repeat
            local set = {}
            for k = 1, 4 do
                x = (x * 48271) % 2147483647   -- (below 2^53: exact in a double)
                words[k] = FILLER_WORDS[x % #FILLER_WORDS + 1]
                set[words[k]] = true
            end
            local fresh_enough = true
            for _, prev in ipairs(taken) do
                local shared = 0
                for w in pairs(set) do if prev[w] then shared = shared + 1 end end
                if shared >= 3 then fresh_enough = false; break end
            end
        until fresh_enough
        local set = {}
        for _, w in ipairs(words) do set[w] = true end
        taken[#taken + 1] = set
        local row = assert(require("luamemo.store").write({ scope = scope, title = (opts.title or "background note") .. " " .. i,
            body = (opts.body or "unconfirmed background fact") .. " " .. i * 7919 .. ": " .. table.concat(words, " "),
            importance = opts.importance, dedup_strategy = "append" }))
        ids[i] = tonumber(row.id)
    end
    return ids
end

--- One row of the usage log as a device or a dev's push would leave it (source and ref nil: this device). A failed insert raises.
function H.search_row(scope, query, ids, source, ref, at)
    local db = require("luamemo.db")
    assert(db.run("INSERT INTO lm_retrieval_feedback (scope, query, candidate_ids, source, source_ref, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        scope, query, db.json(ids), source, ref, at))
end
--- One reinforcement, likewise.
function H.event_row(scope, id, kind, source, ref, at)
    assert(require("luamemo.db").run("INSERT INTO lm_reinforcements (memory_id, scope, event_type, delta, source, source_ref, created_at) VALUES (?, ?, ?, 0.5, ?, ?, ?)",
        id, scope, kind, source, ref, at))
end

--- Create database `name` (a new file, the schema applied). Removed by H.drop_dbs().
--- Returns its path.
function H.create_db(name)
    local path = H.db_path(name)
    for _, sfx in ipairs({ "", "-wal", "-shm" }) do os.remove(path .. sfx) end
    local h = assert(require("luamemo.db").open(path))
    h.close()
    _dbs[#_dbs + 1] = path
    return path
end

--- Remove every database create_db made (best effort, never raises).
function H.drop_dbs()
    for _, path in ipairs(_dbs) do
        for _, sfx in ipairs({ "", "-wal", "-shm" }) do os.remove(path .. sfx) end
    end
    _dbs = {}
end

--- A LUA_PATH for a process started elsewhere (another directory): the checkout `repo`'s modules first, then the path
--- this run was given — never instead of it (luasocket may live only there, as in the luarocks tree on macOS).
function H.repo_lua_path(repo)
    return ("%s/?.lua;%s/?/init.lua;"):format(repo, repo) .. (os.getenv("LUA_PATH") or ";")
end

--- Set / unset a variable of this process's environment (os.getenv sees it; so does a child started after).
local ffi_env
local function env_api()
    if not ffi_env then
        ffi_env = require("luamemo.native.loader").ffi
        pcall(ffi_env.cdef, "int setenv(const char * name, const char * value, int overwrite); int unsetenv(const char * name);")
    end
    return ffi_env.C
end
function H.setenv(name, value) env_api().setenv(name, value, 1) end
function H.unsetenv(name) env_api().unsetenv(name) end

-- the language model's settings (MEMO_GEN_*), which the runner keeps from the developer's shell
local function model_settings()
    local names = {}
    for _, e in ipairs(require("luamemo.settings").LIST) do if e.env:find("^MEMO_GEN_") then names[#names + 1] = e.env end end
    return names
end
--- For a test that sets them itself: none of them is set, here or in the processes it starts.
function H.clear_model_settings() for _, name in ipairs(model_settings()) do H.unsetenv(name) end end

-- The modules that hold a loaded GGUF shim or model — one of each per process, as in luamemo.
local GGUF_MODULES = { "luamemo.embedders.native.ffi_shim", "luamemo.sensing.generate", "luamemo.llm",
                       "luamemo.summarizers.gguf", "luamemo.sensing.extract", "luamemo.embedders.gguf_ffi" }
--- A fresh copy of the modules that hold a loaded shim and model (the loaded one freed first), so the next load is a
--- new one — another stand-in shim, another model → generate, llm.
function H.fresh_gguf()
    pcall(function() package.loaded["luamemo.sensing.generate"].reset() end)
    for _, m in ipairs(GGUF_MODULES) do package.loaded[m] = nil end
    return require("luamemo.sensing.generate"), require("luamemo.llm")
end

--- A copy of the stand-in shim `from` under a name of its own (a numbered file beside it): a library of its own when
--- loaded, so its recorded state (H.stub_state) is only what this copy saw → the copy's path.
local stub_copies = 0
function H.own_stub(from)
    stub_copies = stub_copies + 1
    local p = from:gsub("%.so$", "") .. ("-copy%d.so"):format(stub_copies)
    local q = require("luamemo.util").shell_quote
    os.execute(("cp %s %s"):format(q(from), q(p)))
    return p
end

--- What the stand-in shim at `shim` recorded (lmstub_state): 0 lmrt_quiet's argument, 1 the embedder's threads,
--- 2 the generator's, 3 lmgen_load calls, 4 lmgen_template_of calls, 5 the context lmgen_load was asked for. (The file
--- itself is loaded: the same path gives the library luamemo loaded, so the same state — ffi_shim.load would answer
--- whichever shim it loaded first.)
function H.stub_state(shim, what)
    local ffi = require("luamemo.native.loader").ffi
    pcall(ffi.cdef, "int lmstub_state(int what);")
    return ffi.load(shim).lmstub_state(what)
end

--- Build the stand-in GGUF shim (eval/fixtures/stub_gguf_shim.c, from the checkout run from) at `dest`, with the C
--- compiler's `flags` (e.g. "-DSTUB_054", an older shim) → dest | nil (no cc, or the build failed).
function H.stub_shim(dest, flags)
    local src = (H.sh("pwd")) .. "/eval/fixtures/stub_gguf_shim.c"
    local _, code = H.sh(("cc -O2 -fPIC -shared %s %q -o %q -lm"):format(flags or "", src, dest))
    return code == 0 and dest or nil
end

--- The environment of a `memo` with its own HOME, data and project — none of the
--- runner's MEMO_DB / MEMO_EMBEDDER — as a shell prefix; memo_in runs one command there.
function H.memo_env(home, proj)
    local repo = (H.sh("pwd"))
    local lua_abs = (H.sh("command -v '" .. H.lua_bin():gsub("'", "'\\''") .. "'"))
    local path = H.repo_lua_path(repo)
    return ("env -u MEMO_DB -u MEMO_EMBEDDER HOME=%q XDG_CONFIG_HOME=%q XDG_DATA_HOME=%q MEMO_PROJECT=%q "
        .. "MEMO_LUA=%q LUA_PATH=%q"):format(home, home .. "/.config", home .. "/.local/share", proj, lua_abs, path)
end

--- Run `memo ARGS` in project dir `proj` with environment prefix `env` → output, exit code.
function H.memo_in(env, proj, args)
    return H.sh(("cd %q && %s %q %s </dev/null"):format(proj, env, (H.sh("pwd")) .. "/cli/memo", args))
end

--- A project under `dir` whose memories are all old enough to be summarized, for `memo maintain --summarize` run by hand
--- (no write starts one): the hash embedder, none of this machine's language-model settings. vars: more shell
--- assignments ("NAME=value …"), what they set wins. → {
---   env      the shell prefix, for memo_in and H.mcp
---   memo(args, more_vars) → output, exit code
---   write(scope, bodies)    one note a body, "note 1", "note 2" …
---   rows(scope) → the summaries { title, body, model }, how many notes are still shown }
function H.summarized_project(dir, vars)
    local q = require("luamemo.util").shell_quote
    local home, proj, dbfile = dir .. "/home", dir .. "/proj", dir .. "/memory.db"
    os.execute(("mkdir -p %s %s"):format(q(home), q(proj)))
    local p = { env = "env -u " .. table.concat(model_settings(), " -u ") .. " -u MEMO_GGUF_THREADS -u MEMO_MAINTAIN_THREADS " .. H.memo_env(home, proj)
        .. (" MEMO_DB=%s MEMO_EMBEDDER=hash MEMO_SUMMARIZER_RETENTION_DAYS=0 MEMO_SUMMARIZER_WEIGHT_THRESHOLD=1000"
        .. " MEMO_NO_MAINTENANCE=1 %s"):format(q(dbfile), vars or "") }
    function p.memo(args, more_vars) return H.memo_in(p.env .. " " .. (more_vars or ""), proj, args) end
    function p.write(scope, bodies)
        for i, body in ipairs(bodies) do
            local out, code = p.memo(("write --scope %s --kind note --title %s --body %s"):format(q(scope), q("note " .. i), q(body)))
            assert(code == 0, out)
        end
    end
    function p.rows(scope)
        local db = assert(require("luamemo.db").open(dbfile, { readonly = true }))
        local summaries = db.query("SELECT title, body, json_extract(metadata, '$.model') AS model FROM lm_memories "
            .. "WHERE kind = 'summary' AND scope = ?", scope)
        local shown = db.query("SELECT count(*) AS n FROM lm_memories WHERE kind != 'summary' AND tier >= 1 AND scope = ?", scope)[1].n
        db.close()
        return summaries, shown
    end
    return p
end

--- A benchmark database at `path`, one note a body, for eval/summarizer_bench.lua: with the label every one of them
--- carries (the bench reads no other).
function H.bench_db(path, bodies)
    local q, script = require("luamemo.util").shell_quote, path .. ".lua"
    H.write_file(script, ([[
package.path = "./?.lua;./?/init.lua;" .. package.path
local memory = require("luamemo")
memory.setup({ embedder_local = "hash", embed_dim = 384, skip_embed_probe = true })
local notes = {}
for i, body in ipairs(require("luamemo.json").decode(%q)) do
    notes[i] = { scope = "repo:fx", kind = "fact", title = "note " .. i, body = body, metadata = { role = "note" } }
end
assert(memory.store.write_many(notes, { dedup_strategy = "append" }))
assert(require("luamemo.db").run("INSERT OR REPLACE INTO lm_meta (key, value) VALUES ('bench', '1')"))
]]):format(require("luamemo.json").encode(bodies)))
    local out, code = H.sh(("MEMO_NO_MAINTENANCE=1 MEMO_DB=%s %s %s 2>&1"):format(q(path), q(H.lua_bin()), q(script)))
    assert(code == 0, "the bench database was not built: " .. out)
end

--- Run the MCP server (mcp/server.lua) over stdio, as a client does: initialize, then
--- one request per entry of `calls` — { tool_name, arguments } is a tools/call,
--- { method = M, params = P } any other method. env: a shell prefix of variable
--- assignments; opts.cwd: the server's working directory (default: here).
--- Returns { [i] = the i-th tool's decoded result, or { error = text } — a method's raw
--- result }, the server's stderr.
function H.mcp(env, calls, opts)
    opts = opts or {}
    local json = require("luamemo.json")
    local repo = (H.sh("pwd"))
    local inp, errf = os.tmpname(), os.tmpname()
    local f = assert(io.open(inp, "w"))
    f:write(json.encode({ jsonrpc = "2.0", id = 0, method = "initialize", params = {} }), "\n")
    local raw = {}
    for i, c in ipairs(calls) do
        if c.method then
            raw[i] = true
            f:write(json.encode({ jsonrpc = "2.0", id = i, method = c.method, params = c.params or {} }), "\n")
        else
            f:write(json.encode({ jsonrpc = "2.0", id = i, method = "tools/call",
                params = { name = c[1], arguments = c[2] or {} } }), "\n")
        end
    end
    f:close()
    local p = io.popen(("cd %q && %s %q %q < %q 2> %q"):format(opts.cwd or repo, env or "", H.lua_bin(),
        repo .. "/mcp/server.lua", inp, errf))
    local out = p:read("*a"); p:close()
    local results = {}
    for line in out:gmatch("[^\n]+") do
        local msg = json.decode(line)
        local id = type(msg) == "table" and tonumber(msg.id)
        if id and id > 0 then
            local r = msg.result
            if msg.error then results[id] = { error = tostring(msg.error.message) }
            elseif raw[id] then results[id] = r
            elseif type(r) == "table" and r.isError then results[id] = { error = r.content[1].text }
            elseif type(r) == "table" then results[id] = json.decode(r.content[1].text) or {} end
        end
    end
    local stderr = H.slurp(errf) or ""
    os.remove(inp); os.remove(errf)
    return results, stderr
end

--- An MCP server session over stdio, one request at a time — a client's back and forth
--- (a later call can use what an earlier one returned):
---   local s = H.mcp_session(env); local r = s.call("memory_delete", { … }); s.close()
--- call → the tool's decoded result, or { error = text }; text → its text as sent (the index_* tools answer in prose),
--- or nil, error; close → the server's stderr.
--- opts.cwd: where it starts; opts.cmd: the command that starts it (shell words; default
--- luajit mcp/server.lua) — e.g. `memo mcp`; opts.client: the name it calls itself.
function H.mcp_session(env, opts)
    opts = opts or {}
    local json = require("luamemo.json")
    local repo = (H.sh("pwd"))
    local dir = os.tmpname(); os.remove(dir)
    os.execute(("mkdir -p %q && mkfifo %q"):format(dir, dir .. "/in"))
    local outf, errf = dir .. "/out", dir .. "/err"
    os.execute(("cd %q && %s %s < %q > %q 2> %q &"):format(opts.cwd or repo, env or "",
        opts.cmd or ("%q %q"):format(H.lua_bin(), repo .. "/mcp/server.lua"), dir .. "/in", outf, errf))
    local w = assert(io.open(dir .. "/in", "w"))   -- returns once the server has its end open
    local id = 0
    local function send(method, params)
        id = id + 1
        w:write(json.encode({ jsonrpc = "2.0", id = id, method = method, params = params or {} }), "\n")
        w:flush()
        for _ = 1, 600 do
            for line in (H.slurp(outf) or ""):gmatch("[^\n]+") do
                local msg = json.decode(line)
                if type(msg) == "table" and msg.id == id then return msg end
            end
            os.execute("sleep 0.05")
        end
        error("mcp_session: no answer to request " .. id .. " — stderr: " .. (H.slurp(errf) or ""))
    end
    send("initialize", { clientInfo = opts.client and { name = opts.client, version = "1" } or nil })
    local S = {}
    function S.text(name, args)
        local msg = send("tools/call", { name = name, arguments = args or {} })
        if msg.error then return nil, tostring(msg.error.message) end
        if msg.result.isError then return nil, msg.result.content[1].text end
        return msg.result.content[1].text
    end
    function S.call(name, args)
        local text, err = S.text(name, args)
        if not text then return { error = err } end
        return json.decode(text) or {}
    end
    function S.close()
        w:close()
        os.execute("sleep 0.1")
        local stderr = H.slurp(errf) or ""
        os.execute(("rm -rf %q"):format(dir))
        return stderr
    end
    return S
end

--- Wait (up to ~10 s) for `memo serve`'s "LISTENING <host> <port>" line in its
--- log file. Returns port | nil, and the log text.
function H.wait_port(log_path)
    local text = ""
    for _ = 1, 100 do
        text = H.slurp(log_path) or ""
        local port = tonumber(text:match("LISTENING %S+ (%d+)"))
        if port then return port, text end
        os.execute("sleep 0.1")
    end
    return nil, text
end

return H
