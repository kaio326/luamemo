-- luamemo.cli.probe
--
-- Host environment probes used by `memo calibrate` and `memo doctor`. Pure
-- shell-out, no external deps. Each probe returns { ok = bool, value = ?, err = ? }.

local M = {}

-- Every value a command line carries is quoted: a project directory named x$(…)y ran
-- its command in the project scan, one with a space scanned nothing.
local shq = require("luamemo.util").shell_quote

local function read_cmd(cmd)
    local f = io.popen(cmd .. " 2>/dev/null")
    if not f then return nil end
    local out = f:read("*a")
    local ok = f:close()
    if not ok or not out then return nil end
    return (out:gsub("%s+$", ""))
end

function M.has_command(name)
    local out = read_cmd("command -v " .. name)
    return out ~= nil and out ~= ""
end

function M.gpu()
    if not M.has_command("nvidia-smi") then
        return { ok = false, err = "nvidia-smi not found" }
    end
    local out = read_cmd("nvidia-smi --query-gpu=name,memory.free --format=csv,noheader,nounits")
    if not out or out == "" then
        return { ok = false, err = "nvidia-smi returned no data" }
    end
    -- "GeForce GTX 1080, 7600"
    local name, free_mb = out:match("^([^,]+),%s*(%d+)")
    return { ok = true, value = { name = name, free_mb = tonumber(free_mb) } }
end

function M.docker()
    if not M.has_command("docker") then
        return { ok = false, err = "docker not found" }
    end
    local out = read_cmd("docker info --format '{{.ServerVersion}}'")
    if not out or out == "" then
        return { ok = false, err = "docker daemon not reachable" }
    end
    return { ok = true, value = out }
end

function M.ollama(url)
    url = url or "http://localhost:11434"
    if not M.has_command("curl") then
        return { ok = false, err = "curl not found" }
    end
    local out = read_cmd("curl -fsS --max-time 2 " .. shq(url .. "/api/version"))
    if not out or out == "" then
        return { ok = false, err = "no response from " .. url }
    end
    return { ok = true, value = url }
end

-- embed_ready: can an HTTP embedder config embed RIGHT NOW? Runs one real
-- embedding through the production path (luamemo.embed → the adapter's
-- build_request / parse_response) — reachability alone is not proof the model
-- is pulled / loaded / answering in the adapter's shape.
-- Configures luamemo.embed with `cand`; calibrate's probe mode runs in its own
-- process, so nothing else is using that state.
-- cand: { embedder_adapter, embedder_url (full endpoint), embedder_model? }
-- Returns { ready = bool, dim = n?, reason = str? }.
function M.embed_ready(cand)
    local embed = require("luamemo.embed")
    local ok, cerr = pcall(embed.configure, {
        embedder_adapter = cand.embedder_adapter,
        embedder_url     = cand.embedder_url,
        embedder_model   = cand.embedder_model,
        embed_timeout_ms = cand.timeout_ms or 20000,   -- first call may load the model
    })
    if not ok then return { ready = false, reason = tostring(cerr) } end
    local pok, dim, err = pcall(embed.probe)
    if not pok then return { ready = false, reason = tostring(dim) } end
    if not dim then return { ready = false, reason = tostring(err) } end
    return { ready = true, dim = dim }
end

-- The reranker check's question and its candidates, as many as a search sends and as long as the longest it sends:
-- notes on other things, several of them about ports and databases too, and one that says the answer — past its first
-- 2,000 characters, so a server that reads only the start of a text does not pass.
M.RERANK_QUESTION = "Which port does the staging database listen on?"
local RERANK_ANSWER = "The staging database listens on port 5433."
local RERANK_NEAR = { "The print server listens on port 631.", "The production database is backed up every night at two.",
    "The staging web server was moved to a new host.", "The mail relay listens on port 2525." }
local RERANK_THINGS = { "the login page", "the invoice export", "the image upload", "the search box", "the weekly report",
    "the mobile menu", "the payment form", "the release script", "the help texts", "the colour theme" }
local RERANK_SAID = { "We looked at %s again and kept it as it was.", "A customer asked for a change to %s.",
    "The test for %s failed once and passed after a restart.", "Nobody remembers why %s was written this way.",
    "The new version of %s is shorter and easier to read.", "We agreed to finish %s before the end of the month." }
--- count candidates → hits, the id of the right one.
function M.rerank_candidates(count)
    local hits, right = {}, math.min(14, count)
    local full = require("luamemo.rerankers.cross_encoder").CHUNK_MAX
    for i = 1, count do
        local said, length, n = {}, 0, i
        local function say(line) said[#said + 1] = line; length = length + #line + 1 end
        local special = i == right and RERANK_ANSWER or RERANK_NEAR[i]
        while length < full do
            if special and length >= 2000 then say(special); special = nil end
            say(RERANK_SAID[n % #RERANK_SAID + 1]:format(RERANK_THINGS[(n * 7 + i) % #RERANK_THINGS + 1]))
            n = n + 1
        end
        hits[i] = { id = i, title = "Meeting notes " .. i, body = table.concat(said, " ") }
    end
    return hits, right
end

-- The slowest a search of such memories, the longest it can send, may be for calibrate to switch a reranker on.
M.RERANK_MAX_MS = 3000

-- How long the check waits for one answer (the first call may load the model).
local RERANK_WAIT_MS = 30000

--- An address for a command to copy: one that holds a key is not printed, and *** in its place would be saved.
function M.url_to_copy(url)
    local util = require("luamemo.util")
    return util.redact_url(url) == url and util.shell_quote(url) or "ADDRESS"
end

-- What to do about a request that failed, by what it says. (A key: the address first, or the key would go to the server
-- that is set now.)
local function rerank_hint(why, url)
    local status = why:match(": HTTP (%d%d%d)")
    if status == "401" or status == "403" then
        return (" (it wants a key. In this order: memo secret-store NAME; memo config set MEMO_RERANK_URL %s --user; "
            .. "memo config set MEMO_RERANK_HEADERS '{\"Authorization\":\"Bearer {secret:NAME}\"}' --user; this again)")
            :format(M.url_to_copy(url))
    elseif status == "404" or status == "405"
        or not status and (why:find("cross_encoder: response is not JSON", 1, true)
            or why:find("cross_encoder: unrecognised response", 1, true)) then
        return " (the address must be the whole one: TEI's ends in /rerank)"
    elseif not status and why:find("HTTP error", 1, true) then
        if why:find("timeout", 1, true) then
            return (" (no answer in %d s: it is too slow on this machine, or still loads its model — then this again)")
                :format(RERANK_WAIT_MS / 1000)
        end
        return " (is the server running, and is this its address?)"
    end
    return ""
end

-- rerank_ready: does the user's own rerank server (cfg.rerank_url; TEI's /rerank, or one like it) put the right
-- memory first, and how long does it take? Through luamemo.rerank and its adapter, as a search does it, with as many
-- memories (MEMO_RERANK_TOP_N; five at least, or being first says little). The first call may load the model and is
-- not timed; then the median of three, or the faster of two that are both too slow: over RERANK_MAX_MS, or over the
-- user's own MEMO_RERANK_TIMEOUT_MS, at which a search stops waiting (cfg.rerank_timeout_ms; nil: none set).
-- Returns { ready, count, ms = n?, reason = str? }.
function M.rerank_ready(cfg)
    local rerank, util = require("luamemo.rerank"), require("luamemo.util")
    local count = math.max(5, require("luamemo.store").rerank_pool_size(cfg.rerank_top_n or 20))
    local limit, whose = M.RERANK_MAX_MS, ""
    if (cfg.rerank_timeout_ms or limit) < limit then limit, whose = cfg.rerank_timeout_ms, ", your MEMO_RERANK_TIMEOUT_MS" end
    local ms, too_slow = {}, {}
    for round = 0, 3 do
        local hits, right = M.rerank_candidates(count)
        local t0 = util.now_us()
        local ok, out, err = pcall(rerank.rerank, M.RERANK_QUESTION, hits, {
            rerank_adapter = "cross_encoder", rerank_url = cfg.rerank_url, rerank_model = cfg.rerank_model,
            rerank_headers = cfg.rerank_headers, rerank_timeout_ms = RERANK_WAIT_MS, rerank_top_n = count })
        if not ok or not out then
            local why = tostring(ok and err or out)
            return { ready = false, count = count, reason = why .. rerank_hint(why, cfg.rerank_url or "") }
        end
        if not out[1] or out[1].id ~= right then
            return { ready = false, count = count,
                reason = ("it answered, but did not put the right one of %d test memories first"):format(count) }
        end
        if round > 0 then
            ms[round] = (util.now_us() - t0) / 1000
            if ms[round] > limit then too_slow[#too_slow + 1] = ms[round] end
        end
        if #too_slow == 2 then
            local took = math.min(too_slow[1], too_slow[2])
            return { ready = false, count = count, ms = took, reason = ("it puts the right memory first, but takes %.1f s "
                .. "for a search of %d long memories on this machine (the limit is %g s%s)")
                :format(took / 1000, count, limit / 1000, whose) }
        end
    end
    table.sort(ms)
    return { ready = true, count = count, ms = ms[2] }
end

-- ollama_ready: the reachable Ollama at `base` (from ollama()) serves `model`
-- for embeddings. Returns { ready, url (full endpoint, host-side), model, dim, reason }.
function M.ollama_ready(base, model)
    model = model or "nomic-embed-text"
    local url = base:gsub("/+$", "") .. "/api/embeddings"
    local r = M.embed_ready({ embedder_adapter = "ollama", embedder_url = url, embedder_model = model })
    r.url, r.model = url, model
    if not r.ready then
        r.reason = r.reason .. " (is the model pulled? `ollama pull " .. model .. "`)"
    end
    return r
end

-- parse_docker_port: host address for a container's published port from a
-- `docker ps` Ports column ("127.0.0.1:8081->80/tcp", "0.0.0.0:8081->80/tcp,
-- [::]:8081->80/tcp"). Wildcard binds map to 127.0.0.1. nil when unpublished.
function M.parse_docker_port(ports, container_port)
    container_port = tostring(container_port or 80)
    for ip, hp in (ports or ""):gmatch("([%d%.]+):(%d+)%->" .. container_port .. "/tcp") do
        return (ip == "0.0.0.0" and "127.0.0.1" or ip) .. ":" .. hp
    end
    return nil
end

-- tei_ready: the first RUNNING TEI sidecar (a docker container from the
-- text-embeddings-inference image with a published port) that answers a real
-- embedding. Returns { ready, url (host-side /embed endpoint), model, dim,
-- container, reason }; model comes from TEI's /info.
function M.tei_ready()
    if not M.has_command("docker") then return { ready = false, reason = "docker not found" } end
    local out = read_cmd("docker ps --format '{{.Names}}\t{{.Image}}\t{{.Ports}}'")
    local reason = "no running text-embeddings-inference container"
    for line in (out or ""):gmatch("[^\n]+") do
        local name, image, ports = line:match("^([^\t]*)\t([^\t]*)\t?(.*)$")
        if image and image:find("text%-embeddings%-inference", 1, false) then
            local hostport = M.parse_docker_port(ports, 80)
            if not hostport then
                reason = "TEI container " .. name .. " has no published port"
            else
                local base = "http://" .. hostport
                local model
                local http = require("luamemo.http")
                local st, body = http.request(base .. "/info", { method = "GET", timeout_ms = 3000 })
                if st == 200 and body then
                    local info = require("luamemo.json").decode(body)
                    model = type(info) == "table" and info.model_id or nil
                end
                local r = M.embed_ready({ embedder_adapter = "tei", embedder_url = base .. "/embed" })
                if r.ready then
                    r.url, r.model, r.container = base .. "/embed", model or "unknown", name
                    return r
                end
                reason = "TEI container " .. name .. " at " .. base .. ": " .. tostring(r.reason)
            end
        end
    end
    return { ready = false, reason = reason }
end

function M.ram_mb()
    -- Linux: /proc/meminfo MemAvailable
    local f = io.open("/proc/meminfo", "r")
    if not f then return { ok = false, err = "/proc/meminfo not readable" } end
    local meminfo = f:read("*a"); f:close()
    local kb = meminfo:match("MemAvailable:%s*(%d+)")
    if not kb then return { ok = false, err = "MemAvailable not found" } end
    return { ok = true, value = math.floor(tonumber(kb) / 1024) }
end

-- Project scan: file extension census, shown only. calibrate measures the machine: nothing found in a project
-- changes what it recommends (owner, 2026-12-29).
function M.scan_project(root)
    root = root or "."
    local out = read_cmd(string.format(
        "find %s -type f -not -path '*/node_modules/*' -not -path '*/.git/*' " ..
        "-not -path '*/.venv/*' -not -path '*/__pycache__/*' 2>/dev/null " ..
        -- (POSIX: \+ is GNU sed's; macOS's found no extension at all)
        "| sed -n 's/.*\\.\\([A-Za-z0-9][A-Za-z0-9]*\\)$/\\1/p' | sort | uniq -c | sort -rn | head -20",
        shq(root)))
    local ext_census = {}
    if out then
        for line in out:gmatch("[^\n]+") do
            local count, ext = line:match("^%s*(%d+)%s+(.+)$")
            if count and ext then
                table.insert(ext_census, { ext = ext, count = tonumber(count) })
            end
        end
    end
    return { ext_census = ext_census }
end

-- gguf: can this host run the in-process GGUF embedder (luamemo.embedders.gguf_ffi)?
-- Needs LuaJIT (FFI) at runtime, plus a runtime: the shim already built, a prebuilt one for this machine, or a C
-- toolchain + cmake + git to build the shim
-- (and llama.cpp, if not already built). Reports which pieces are missing so the
-- guide can tell the user exactly what to install.
--- Can the in-process GGUF embedder run here? LuaJIT, and a shim — already there (built,
--- or installed by `memo gguf install`), prebuilt for this machine in this release, or
--- buildable (a C toolchain, cmake, git). `prebuilt`: the bundle `memo gguf install` gets.
function M.gguf()
    local have_luajit = M.has_command("luajit")
    local have_cc     = M.has_command("cc") or M.has_command("gcc")
    local have_cmake  = M.has_command("cmake")
    local have_git    = M.has_command("git")
    local shim_mod    = require("luamemo.embedders.native.ffi_shim")
    local have_shim   = not shim_mod.missing()
    local prebuilt    = (not have_shim) and require("luamemo.embedders.native.bundle").available() or nil
    local buildable   = have_cc and have_cmake and have_git
    local missing = {}
    if not have_luajit then missing[#missing + 1] = "luajit" end
    if not (have_shim or prebuilt or buildable) then
        if not have_cc     then missing[#missing + 1] = "cc/gcc" end
        if not have_cmake  then missing[#missing + 1] = "cmake" end
        if not have_git    then missing[#missing + 1] = "git" end
    end
    return {
        ok      = have_luajit and (have_shim or prebuilt ~= nil or buildable),
        luajit  = have_luajit, cc = have_cc, cmake = have_cmake, git = have_git,
        shim    = have_shim, prebuilt = prebuilt,
        missing = missing,
    }
end

-- The model the gguf setup guide downloads (step 2): EmbeddingGemma 2 (8K context; it
-- needs llama.cpp b11829 or newer — this release's runtime — and its task prompts,
-- MEMO_EMBED_PROMPTS=auto). The one before it is still found, and works as it did.
M.GGUF_DEFAULT_MODEL = "embeddinggemma-2-Q8_0.gguf"
M.GGUF_DEFAULT_URL = "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-Q8_0.gguf"
M.GGUF_PREVIOUS_MODELS = { "embeddinggemma-300M-Q8_0.gguf" }

local file_exists = require("luamemo.util").exists

-- Where a gguf embedding model already sits: MEMO_GGUF_MODEL / MEMO_GEMMA_MODEL /
-- MEMO_EMBEDDER_MODEL when they name an existing file, else the guide's default
-- download path (~/models/<GGUF_DEFAULT_MODEL>), else the model it replaced. nil when
-- none exists.
function M.gguf_model_path()
    for _, var in ipairs({ "MEMO_GGUF_MODEL", "MEMO_GEMMA_MODEL", "MEMO_EMBEDDER_MODEL" }) do
        local v = os.getenv(var)
        if file_exists(v) then return v end
    end
    local home = os.getenv("HOME")
    if not home then return nil end
    local names = { M.GGUF_DEFAULT_MODEL }
    for _, n in ipairs(M.GGUF_PREVIOUS_MODELS) do names[#names + 1] = n end
    for _, n in ipairs(names) do
        local p = home .. "/models/" .. n
        if file_exists(p) then return p end
    end
    return nil
end

--- The settings a GGUF model is used with: { max_chars, prompts } — EmbeddingGemma 2 reads
--- 8K tokens (24,000 characters) and is trained with task prompts; the 300M model reads 2K
--- (8,000) and gains little from them, so it is left as it was.
function M.gguf_model_settings(path)
    local name = tostring(path or ""):lower()
    if name:find("embeddinggemma%-2") then return { max_chars = 24000, prompts = "auto" } end
    return { max_chars = 8000 }
end

--- The static embedder (pure Lua, luamemo.embedders.static): can it run RIGHT NOW? → { ready, name, dim, size,
--- reason }. `ram` is ram_mb()'s answer. The model is the one MEMO_STATIC_MODEL names; unset (the static embedder has
--- no default), the one luamemo.models.pick_static picks for this machine's free memory, else another listed static
--- model that is installed and answers. Ready when one real embedding succeeds in this process — the loader is safe
--- on any file, and nothing native is loaded. Not ready and unset: name is the pick, size its download in bytes (what
--- calibrate offers).
function M.static_ready(ram)
    local static, models = require("luamemo.embedders.static"), require("luamemo.models")
    local function try(spec)
        local cfg = { static_model = spec }
        local e = models.get(spec)
        local out = { name = spec, size = e and models.size(e) or nil }
        local dir, why = static.locate(cfg)
        if not dir then out.reason = why; return out end
        local ok, err = static.selftest(cfg)
        if not ok then out.reason = "selftest failed: " .. tostring(err); return out end
        out.ready, out.dim = true, static.dim(cfg)
        return out
    end
    local set = require("luamemo.settings").static_model({})
    if set then return try(set) end
    local pick = models.pick_static(ram and ram.ok and ram.value or nil)
    local first = try(pick)
    if first.ready then return first end
    for _, e in ipairs(models.LIST) do   -- (an installed one is kept: never a second download; try() finds it)
        if e.kind == "static" and e.name ~= pick then
            local other = try(e.name)
            if other.ready then return other end
        end
    end
    return first
end

-- Directory holding the luamemo/ module tree this file was loaded from, so a
-- luajit subprocess resolves the same modules.
local function module_root()
    local src = debug.getinfo(1, "S").source:gsub("^@", "")
    return src:match("^(.*)[/\\]luamemo[/\\]cli[/\\]probe%.lua$")
        or (src:match("^luamemo[/\\]cli[/\\]probe%.lua$") and ".")
end

-- gguf_ready: can the in-process embedder run RIGHT NOW? Stronger than gguf().ok
-- (which only says it could be built): the shim must be built, a model file
-- present, and one real embedding must succeed under luajit — files existing is
-- not proof that libllama loads. Loads the model once (~1-2 s); call only when
-- gguf().ok. Returns { ready = bool, model = path?, dim = n?, reason = str? }.
function M.gguf_ready()
    local shim = require("luamemo.embedders.native.ffi_shim")
    if shim.missing() then
        return { ready = false, reason = "native shim not built" }
    end
    local model = M.gguf_model_path()
    if not model then
        return { ready = false, reason = "no GGUF model found (MEMO_GGUF_MODEL or ~/models/"
            .. M.GGUF_DEFAULT_MODEL .. ")" }
    end
    local root = module_root()
    if not root then return { ready = false, reason = "cannot locate the luamemo module tree" } end
    local code = 'local e = require("luamemo.embedders.gguf_ffi") '
        .. 'local ok, err = e.selftest({}) '
        .. 'io.write(ok and ("OK " .. tostring(e.dim({}))) or ("ERR " .. tostring(err)))'
    -- This process's module paths (memo keeps only absolute entries), not ";;": the
    -- defaults would put the working directory (./?.lua) back in front.
    local out = read_cmd(("MEMO_GGUF_MODEL=%s LUA_PATH=%s LUA_CPATH=%s luajit -e %s"):format(
        shq(model), shq(root .. "/?.lua;" .. root .. "/?/init.lua;" .. package.path),
        shq(package.cpath), shq(code)))
    local dim = out and out:match("^OK (%d+)$")
    if dim then return { ready = true, model = model, dim = tonumber(dim) } end
    return { ready = false, model = model,
             reason = "selftest failed: " .. ((out and out:gsub("^ERR ", "")) or "luajit did not run") }
end

-- generative: recommend the in-process generative model for sensing "dreams"
-- extraction (luamemo.sensing.generate). It runs on the SAME runtime as the gguf
-- embedder. With a GPU that has enough free VRAM we recommend the 4B instruct
-- model on GPU — it labels/extracts far more reliably than the 1B model, which
-- is precision-first but weak at open extraction. Otherwise the 1B model on CPU,
-- the zero-dependency floor. NOTE: GPU offload (n_gpu != 0) additionally requires
-- a CUDA-built libllama; we surface that as a prerequisite rather than probe it.
local VRAM_MB_FOR_4B = 3800   -- gemma-3-4b Q4_K_M weights (~2.6GB) + context/KV headroom

function M.generative()
    local g = M.gguf()
    if not g.ok then
        return { ok = false, err = "generative sensing needs the gguf runtime (LuaJIT + the GGUF runtime: memo gguf status)",
                 missing = g.missing }
    end
    local gpu = M.gpu()
    if gpu.ok and gpu.value and (tonumber(gpu.value.free_mb) or 0) >= VRAM_MB_FOR_4B then
        return {
            ok = true, device = "gpu", model = "gemma-3-4b-it", quant = "Q4_K_M", n_gpu = -1,
            gpu = gpu.value,
            note = "GPU offload requires a CUDA-built libllama — rebuild llama.cpp with -DGGML_CUDA=ON, "
                .. "then set MEMO_GEN_NGL=-1.",
        }
    end
    return {
        ok = true, device = "cpu", model = "gemma-3-1b-it", quant = "Q4_K_M", n_gpu = 0,
        gpu = (gpu.ok and gpu.value) or nil,
    }
end

return M
