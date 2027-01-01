-- luamemo.cli.doctor
--
-- `memo doctor` — health check. Reads live DB stats via the same
-- M.corpus_health_check() the boot WARN uses, then prints a structured
-- OK/WARN/FAIL report with concrete recommendations.
--
-- Reads the same settings as every other memo command (.luamemorc / MEMO_*).
--
-- Exit codes: 0 = OK / WARN, 1 = FAIL (truncation > 10%, DB error, settings, the embedder not
-- answering one embedding of MEMO_EMBED_DIM's size — a service down, a model missing (memo model
-- install), a wrong dimension —, the GGUF runtime missing while the embedder is gguf_ffi, or not loading
-- while the embedder or the language model runs on it, a language model whose chat format luamemo can't
-- write), 2 = unknown flag.

local M = {}

local function fmt_int(n)
    -- 12345 -> "12_345"
    n = tostring(n)
    return (n:reverse():gsub("(%d%d%d)", "%1_"):reverse():gsub("^_", ""))
end

local function parse_flags(argv)
    for _, a in ipairs(argv) do
        io.stderr:write("memo doctor: unknown flag: " .. a .. "\n")
        os.exit(2)
    end
end

function M.run(argv)
    parse_flags(argv or {})

    local lm = require("luamemo")
    -- (the embedder is checked below, as a line of the report: a missing model or a wrong MEMO_EMBED_DIM must not hide
    -- the rest of it)
    local cfg = require("luamemo.cli._common").config_from_env()
    cfg.skip_embed_probe = true
    local ok, err = pcall(lm.setup, cfg)
    if not ok then
        io.stderr:write("memo doctor: luamemo can't start — " .. tostring(err) .. "\n"
            .. "  Check the settings (memo config check), or run memo calibrate.\n")
        os.exit(1)
    end

    local stats, err = lm.corpus_health_check()
    if not stats then
        io.stderr:write("memo doctor: " .. tostring(err) .. "\n")
        os.exit(1)
    end

    io.write("memo doctor — corpus health\n")
    io.write("===========================\n")
    io.write(string.format("  database:     %s\n", tostring(require("luamemo.db").path())))
    io.write(string.format("  storage:      SQLite %s\n", require("luamemo.native.sqlite").version()))
    local embed_model = require("luamemo.embed").model_name(lm.config)
    io.write(string.format("  embedder:     %s%s (dim=%d)\n",
        lm.config.embedder_local or lm.config.embedder_adapter or "?",
        embed_model ~= "" and (" " .. embed_model) or "", lm.config.embed_dim or 0))
    if lm.config.embedder_local == "static" then   -- (where its model is: luamemo.models)
        local dir, why = require("luamemo.embedders.static").locate(lm.config)
        io.write(string.format("    model:        %s\n", dir or ("missing — " .. why)))
    end
    io.write(string.format("  embed_max_chars: %s\n",
        lm.config.embed_max_chars and tostring(lm.config.embed_max_chars) or "unset"))
    io.write("\n")
    io.write(string.format("  rows:         %s\n", fmt_int(stats.rows)))
    io.write(string.format("  avg chars:    %s\n", fmt_int(stats.avg_chars)))
    io.write(string.format("  p95 chars:    %s\n", fmt_int(stats.p95_chars)))
    io.write(string.format("  max chars:    %s\n", fmt_int(stats.max_chars)))
    io.write(string.format("  truncated:    %s (or without a vector)\n", fmt_int(stats.truncated)))
    io.write("\n")

    -- The language model every generative feature shares (luamemo.llm): one setting, and what follows from it.
    local llm = require("luamemo.llm")
    local model = llm.model(lm.config)
    local problem = model and llm.problem(lm.config)
    io.write(string.format("  language model: %s\n", model
        and (llm.basename(lm.config) .. (problem and "  (" .. problem .. ")" or ""))
        or "none (MEMO_GEN_MODEL unset)"))
    local engine = model and llm.engine(lm.config)   -- (nil for a MEMO_GEN_BACKEND that is none: `problem` says so)
    if engine then
        io.write(string.format("    engine:       %s%s\n", engine == "nn" and "luamemo's own" or "the GGUF runtime (llama.cpp)",
            llm.is_gguf(model) and ("  (MEMO_GEN_BACKEND=" .. llm.setting(lm.config, "gen_backend") .. ")") or ""))
    end
    -- The chat format its prompts are written in (read from the model's template without loading its weights): with
    -- none it can write, every generative feature fails (FAIL below); an old runtime's guess is a WARN.
    local format_fail, format_warn, same_warn
    if model and not problem then
        local markup, how, mark = llm.format(lm.config)
        io.write(string.format("    format:       %s\n", markup and (markup .. "  (" .. how .. ")") or how))
        if mark == "assumed" then format_warn = "language model format: " .. how
        elseif not markup and mark ~= "unchecked" then format_fail = "language model format: " .. how end
    end
    local maintenance = require("luamemo.maintenance")
    io.write(string.format("    summarizer:   %s  (MEMO_SUMMARIZER_ADAPTER=%s)%s\n",
        require("luamemo.summarizers._common").adapter_name(lm.config), tostring(lm.config.summarizer_adapter or "noop"),
        maintenance.local_model(lm.config) and ""
            or "; a remote model: memory_summarize and memo consolidate use it, the background maintenance never does"))
    local fold = require("luamemo.fold")
    local last
    local lf = io.open(fold.log_path(), "rb")
    if lf then
        for line in lf:lines() do if line:find('"run":"maintain"', 1, true) then last = line:match('"at":"([^"]+)"') or last end end
        lf:close()
    end
    io.write(string.format("    maintenance:  %s%s\n",
        maintenance.background() and "in the background (memo maintain)" or "inside the write that makes it due",
        last and ("; last run " .. last) or "; no run logged yet"))
    local settings = require("luamemo.settings")
    -- where "the same memory" comes from (settings.same_memory says): the setting, the value measured for this
    -- embedder, or neither (a warning)
    local same, from = settings.same_memory(lm.config)
    local same_from = type(from) == "table" and ("measured for " .. from.name) or from
    if not same_from then
        same_warn = ("the same-memory threshold was never measured for this embedder: %.2f is a guess — measure it "
            .. "(eval/clustering_probe.lua, in a checkout) or set MEMO_DEDUP_THRESHOLD"):format(same)
    end
    io.write(string.format("    same memory:  dedup %.2f · miss %.2f · merge %.2f · reinforce %.2f  (%s)\n",
        same,
        settings.same_memory(lm.config, "miss_threshold"),
        settings.same_memory(lm.config, "consolidate_threshold"),
        settings.same_memory(lm.config, "consolidate_reinforce_threshold"), same_from or "unmeasured"))
    for _, l in ipairs(require("luamemo.feedback").status_lines(lm.config)) do io.write(l, "\n") end
    -- The rules this repository keeps for coding agents (luamemo.rules_sync); a file that can't be used is a WARN below.
    local rules_sync = require("luamemo.rules_sync")
    local rules, rules_note = rules_sync.refresh()
    local rules_warn = {}
    if rules then
        io.write("    ", rules_sync.summary(rules), "\n")
        local problems, more = rules_sync.problems(rules)
        for i, p in ipairs(problems) do rules_warn[i] = "a rule file: " .. p end
        if more > 0 then rules_warn[#rules_warn + 1] = ("%d more like these: memo index rules"):format(more) end
    elseif lm.config.rules_enabled == false then
        io.write("    rules:        none kept (MEMO_RULES is off)\n")
    elseif not rules_note then
        io.write("    rules:        none kept for this project; memo index rules loads the ones it has "
            .. "(CLAUDE.md, AGENTS.md, …)\n")
    end
    if rules_note then rules_warn[#rules_warn + 1] = rules_note end
    io.write("\n")

    -- The MCP clients that started luamemo here, and what an old one loses (luamemo.clients).
    local client_lines, clients_ok = require("luamemo.clients").report()
    for _, l in ipairs(client_lines) do
        io.write((clients_ok and "[INFO] " or "[WARN] ") .. l .. "\n")
    end
    io.write("\n")

    -- Claude Code: the hooks, the CLAUDE.md block, memory notes still in files (luamemo.cli.agent).
    local agent_ok, agent_lines = pcall(function()
        local agent = require("luamemo.cli.agent")
        return agent.render(agent.check())
    end)
    if agent_ok and #agent_lines > 0 then
        for _, l in ipairs(agent_lines) do io.write(l, "\n") end
        io.write("\n")
    end

    local exit_code = 0
    -- The in-process GGUF embedder can't run without its runtime (the same message memo gguf status
    -- and the embedder's own error give).
    local ffi_shim = require("luamemo.embedders.native.ffi_shim")
    local gguf_embedder = lm.config.embedder_local == "gguf_ffi"
    local shim_why = gguf_embedder and ffi_shim.missing(lm.config) or nil
    -- Nor can the language model on llama.cpp (`problem` says so above when it is missing); both need one that loads. An
    -- older one still works, but not for everything.
    local runtime_warn
    if not shim_why and (gguf_embedder or (engine == "llama" and not problem)) then
        local loaded, lib = pcall(ffi_shim.load, lm.config)
        if loaded then runtime_warn = ffi_shim.too_old(lib)
        else shim_why = "the GGUF runtime doesn't load: " .. tostring(lib) end
    end
    if shim_why then
        io.write("[FAIL] " .. shim_why .. "\n")
        exit_code = 1
    end
    -- One real embedding, as every search and write makes: the embedder answers, with MEMO_EMBED_DIM's size. (Not
    -- one on the GGUF runtime when that is missing or doesn't load: the line above says why.)
    local embed_err = not (gguf_embedder and shim_why) and select(2, require("luamemo.embed").probe()) or nil
    if embed_err then
        io.write("[FAIL] the embedder doesn't answer: " .. tostring(embed_err) .. "\n")
        exit_code = 1
    end
    if format_fail then
        io.write("[FAIL] " .. format_fail .. "\n")
        exit_code = 1
    end
    if runtime_warn then io.write("[WARN] " .. runtime_warn .. "\n") end
    if format_warn then io.write("[WARN] " .. format_warn .. "\n") end
    if same_warn then io.write("[WARN] " .. same_warn .. "\n") end
    for _, w in ipairs(rules_warn) do io.write("[WARN] " .. w .. "\n") end
    -- a backup kept because the database lost more than half its memories (luamemo.backup): the person's to delete
    local backup = require("luamemo.backup")
    local kept = backup.kept()
    for _, k in ipairs(kept) do io.write("[WARN] " .. backup.kept_text(k) .. "\n") end
    if #stats.warnings == 0 then
        if exit_code == 0 and not runtime_warn and not format_warn and not same_warn and #rules_warn == 0 and #kept == 0 then
            io.write("[OK] No issues detected.\n")
        end
    else
        for _, w in ipairs(stats.warnings) do
            io.write("[WARN] " .. w .. "\n")
        end
        if stats.rows > 0 then
            local ratio = stats.truncated / stats.rows
            if ratio > 0.10 then
                io.write("\n[FAIL] Truncation ratio " ..
                    string.format("%.1f%%", ratio * 100) ..
                    " exceeds 10% — recall is materially degraded. " ..
                    "What to do is in the warning above.\n")
                exit_code = 1
            end
        end
    end

    os.exit(exit_code)
end

return M
