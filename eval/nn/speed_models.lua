-- eval/nn/speed_models.lua — the GGUF files the G-SPEED runs use (plan 7.9; the ARM speed job of plan 7.7), pinned:
-- each one's source, revision, size and SHA-256, and its licence. Dev and CI only: luamemo never downloads these for a
-- user. A download goes through luamemo.fetch (HTTPS only, redirects too; kept only when its SHA-256 is the pinned one)
-- and a file already in DIR is checked against its pin before it is used — every file is then read by llama.cpp and
-- by the engine's own GGUF reader, which checks every offset before it reads a byte.
--
--   luajit eval/nn/speed_models.lua list                    name, kind, size, licence and source of each
--   luajit eval/nn/speed_models.lua fetch DIR [NAME…]       download what DIR lacks, check what it has (default: all)
--   luajit eval/nn/speed_models.lua flags DIR [NAME…]       speed_bench's arguments for them: --llama NAME=DIR/FILE …
--                                                           (DIR must hold no white space: the flags are split on it)
-- Exit: 0 · 1 a download or a check failed · 2 usage.
--
-- (SmolLM2-135M F32 / BF16 of the 7.9 table are converted locally from the f16 file by llama.cpp's own tools, not
-- downloaded: not listed.)

package.path = "./?.lua;./?/init.lua;" .. package.path

local M = {}

local HF = "https://huggingface.co/%s/resolve/%s/%s"
M.MODELS = {
    { name = "smol135-q8_0", kind = "llama", repo = "bartowski/SmolLM2-135M-Instruct-GGUF",
      rev = "09816acd5d99df7be770d85ea30822623dab342c", file = "SmolLM2-135M-Instruct-Q8_0.gguf", size = 144811360,
      sha256 = "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83", licence = "Apache-2.0" },
    { name = "smol135-q4_k_m", kind = "llama", repo = "bartowski/SmolLM2-135M-Instruct-GGUF",
      rev = "09816acd5d99df7be770d85ea30822623dab342c", file = "SmolLM2-135M-Instruct-Q4_K_M.gguf", size = 105454432,
      sha256 = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d", licence = "Apache-2.0" },
    { name = "smol135-f16", kind = "llama", repo = "bartowski/SmolLM2-135M-Instruct-GGUF",
      rev = "09816acd5d99df7be770d85ea30822623dab342c", file = "SmolLM2-135M-Instruct-f16.gguf", size = 270885952,
      sha256 = "f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57", licence = "Apache-2.0" },
    { name = "smol360-q8_0", kind = "llama", repo = "bartowski/SmolLM2-360M-Instruct-GGUF",
      rev = "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec", file = "SmolLM2-360M-Instruct-Q8_0.gguf", size = 386405280,
      sha256 = "c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b", licence = "Apache-2.0" },
    { name = "smol360-q4_k_m", kind = "llama", repo = "bartowski/SmolLM2-360M-Instruct-GGUF",
      rev = "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec", file = "SmolLM2-360M-Instruct-Q4_K_M.gguf", size = 270590880,
      sha256 = "2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2", licence = "Apache-2.0" },
    { name = "minilm-q8_0", kind = "bert", repo = "second-state/All-MiniLM-L6-v2-Embedding-GGUF",
      rev = "544f204f2eaa2d71361ffc74d6df7170285b286a", file = "all-MiniLM-L6-v2-Q8_0.gguf", size = 25008064,
      sha256 = "263215c3cadd6e16740741a7624ab4cbb6c8e777688bd5331ecfbf5681c2f8ed", licence = "Apache-2.0" },
}
local BY = {}
for _, m in ipairs(M.MODELS) do BY[m.name] = m end

function M.url(m) return HF:format(m.repo, m.rev, m.file) end

--- The models named (all when none) → list | nil, why
function M.pick(names)
    if #names == 0 then return M.MODELS end
    local out = {}
    for _, n in ipairs(names) do
        if not BY[n] then return nil, "no listed model " .. n .. " (see: speed_models.lua list)" end
        out[#out + 1] = BY[n]
    end
    return out
end

--- Download what `dir` lacks and check what it has → true | nil, why
function M.fetch(dir, list)
    local fetch, util = require("luamemo.fetch"), require("luamemo.util")
    for _, m in ipairs(list) do
        local path = dir .. "/" .. m.file
        if util.exists(path) then
            local got = fetch.sha256_file(path)
            if got ~= m.sha256 then return nil, ("%s is not the pinned file (SHA-256 %s, want %s)"):format(path, got, m.sha256) end
            io.stderr:write(("checked %s\n"):format(path))
        else
            io.stderr:write(("downloading %s (%d MB) from %s\n"):format(m.file, math.floor(m.size / 1e6), m.repo))
            local ok, why = fetch.get(M.url(m), path, m.sha256)
            if not ok then return nil, m.file .. ": " .. why end
        end
    end
    return true
end

function M.main(argv)
    local cmd, dir = argv[1], argv[2]
    local names = {}
    for k = 3, #argv do names[#names + 1] = argv[k] end
    if cmd == "list" and not dir then
        for _, m in ipairs(M.MODELS) do
            io.write(("%-16s %-6s %5d MB  %-10s %s@%s/%s\n"):format(m.name, m.kind, math.floor(m.size / 1e6), m.licence,
                m.repo, m.rev:sub(1, 7), m.file))
        end
        return 0
    end
    if (cmd ~= "fetch" and cmd ~= "flags") or not dir then
        io.stderr:write("usage: luajit eval/nn/speed_models.lua list | fetch DIR [NAME…] | flags DIR [NAME…]\n")
        return 2
    end
    local list, why = M.pick(names)
    if not list then io.stderr:write("speed_models: " .. why .. "\n"); return 2 end
    if cmd == "fetch" then
        local ok, ferr = M.fetch(dir, list)
        if not ok then io.stderr:write("speed_models: " .. ferr .. "\n"); return 1 end
        return 0
    end
    if dir:find("%s") then io.stderr:write("speed_models: DIR holds white space\n"); return 2 end
    local flags = {}
    for _, m in ipairs(list) do flags[#flags + 1] = ("--%s %s=%s/%s"):format(m.kind, m.name, dir, m.file) end
    io.write(table.concat(flags, " "), "\n")
    return 0
end

-- Run as a script (not when a test requires it), as eval/nn_bench.lua decides it
if arg and arg[0] and (arg[0] == "speed_models.lua" or arg[0]:match("[/\\]speed_models%.lua$")) then os.exit(M.main(arg)) end
return M
