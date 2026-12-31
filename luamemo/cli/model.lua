-- luamemo.cli.model
--
-- `memo model [status]` — the models luamemo lists (luamemo.models): each one's kind, size, licence and source, whether
-- it is installed and intact (every file's SHA-256 checked), what an install cut short has left, and the static
-- embedder's model in use here.
-- `memo model install [NAME]` — download a listed model (no name: luamemo.models.pick_static for this machine's
-- free memory, potion-base-8M-q8 with less than 1 GiB available, potion-base-8M-f16 otherwise; unlike memo
-- calibrate, it does not look at what is installed or set) from luamemo's GitHub releases, check every file against
-- the SHA-256 this install ships, put it in place; then print the settings that switch a project to it, and, for a
-- language model, what it still needs to run here. Nothing is switched for you: the models are a project's choice. Cut
-- short, the same command goes on where it stopped. At a terminal each download shows its progress.
-- --quiet: only what is downloaded and the result (memo calibrate's offer, which sets the project up itself).
-- Exit: 0 ok, 1 not possible / failed, 2 usage.

local M = {}

local models = require("luamemo.models")
local util = require("luamemo.util")

-- What a model is, for a list: "static, 256 dimensions", "language model"
local function kind_text(e)
    return e.dim and ("%s, %d dimensions"):format(e.kind, e.dim) or e.kind .. " model"
end

local function switch_text(e)
    if e.kind == "language" then
        local missing = require("luamemo.llm").problem({ gen_model = e.name })
        return table.concat({
            "  To use it in a project (from that project's folder), for its summaries and memo sense --generative:",
            "    memo config set MEMO_GEN_MODEL " .. e.name,
            "  then restart the MCP server in your client.",
        }, "\n") .. "\n" .. (missing and "  It can't run here yet — " .. missing .. "\n" or "")
    end
    return table.concat({
        "  To use it in a project (from that project's folder):",
        "    memo config set MEMO_EMBEDDER static",
        "    memo config set MEMO_STATIC_MODEL " .. e.name,
        "    memo config set MEMO_EMBED_DIM " .. e.dim,
        "    memo config unset MEMO_EMBEDDER_URL        (if set)",
        "  then restart the MCP server in your client, and re-embed what is stored:  memo reembed --all",
    }, "\n") .. "\n"
end

local function status()
    io.write("Models luamemo lists (" .. models.root() .. ")\n")
    for _, e in ipairs(models.LIST) do
        io.write(("  %s — %s, %s, %s\n"):format(e.name, kind_text(e), util.size_text(models.size(e)), e.licence))
        io.write(("    source:  %s @ %s\n    state:   "):format(e.source, e.revision:sub(1, 7)))
        io.flush()   -- (a language model's checksum takes seconds)
        local dir, why = models.installed(e, { verify = true })
        io.write((dir and ("installed, checksums match: " .. dir) or why) .. "\n")
        local left, stage = models.unfinished(e)
        if left then
            io.write(("    unfinished: %s of %s have arrived (%s); memo model install %s goes on with them\n"):format(
                util.size_text(left), util.size_text(models.size(e)), stage, e.name))
        end
    end
    local cfg = require("luamemo.cli._common").config_from_env()
    if cfg.embedder_local == "static" then
        local dir, why, spec = require("luamemo.embedders.static").locate(cfg)
        io.write(("\nThis project's embedder: static, MEMO_STATIC_MODEL=%s → %s\n"):format(spec or "(not set)",
            dir or ("not usable: " .. tostring(why))))
    end
    return 0
end

local function install(name, quiet)
    name = name or models.pick_static(require("luamemo.cli.probe").ram_mb().value)
    local e = models.get(name)
    if not e then
        io.stderr:write(("memo model install: %s is not a model luamemo lists (%s)\n"):format(name, models.names()))
        return 1
    end
    if not quiet then
        io.write(("%s — %s, %s licence (%s @ %s)\n"):format(e.name, util.size_text(models.size(e)), e.licence, e.source,
            e.revision:sub(1, 7)))
    end
    local dir, why = models.install(name, { progress = util.exec_ok(os.execute("[ -t 2 ]")),
        say = function(line) io.write("  ", line, "\n"); io.flush() end })
    if not dir then
        io.stderr:write((quiet and "  " or "memo model install: ") .. tostring(why) .. "\n")
        return 1
    end
    io.write("  installed, checksums match: " .. dir .. "\n")
    if not quiet then io.write(switch_text(e)) end
    return 0
end

-- `install [NAME] [--quiet]`'s arguments (argv[2..]) → true, name, quiet | nil when they are not that
local function install_args(argv)
    local name, quiet
    for i = 2, #argv do
        if argv[i] == "--quiet" and not quiet then quiet = true
        elseif argv[i]:sub(1, 1) ~= "-" and not name then name = argv[i]
        else return nil end
    end
    return true, name, quiet
end

local function command(argv)
    local cmd = argv[1] or "status"
    if cmd == "status" and not argv[2] then return status() end
    if cmd == "install" then
        local ok, name, quiet = install_args(argv)
        if ok then return install(name, quiet) end
    end
    io.stderr:write("memo model: unknown command " .. table.concat(argv, " ") .. " (memo model --help)\n")
    return 2
end

function M.run(argv) os.exit(command(argv)) end

return M
