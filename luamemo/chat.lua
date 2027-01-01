-- luamemo.chat — the chat formats luamemo writes a language model's turns in, and where its answers end: the one place
-- that knows them (plan Phase 6.5). Both engines read a .gguf's format from its chat template
-- (tokenizer.chat_template) through here: luamemo.sensing.generate (llama.cpp) and luamemo.llm_nn (luamemo's own).
--
--   chat.markups()                    → the format names, in the order they are tried
--   chat.wrap(text, name[, defaults]) → `text` as a user turn, the model's turn opened (control markers in it defanged)
--   chat.markup_of_template(tmpl)     → name | nil, why
--   chat.system_of_template(tmpl)     → the template's default system turn | nil
--   chat.opening_of_template(tmpl)    → chat.NO_THINKING | nil
--   chat.of_template(tmpl)            → { name, how, defaults } | nil, why   (all three, for a caller that reads one)
--   chat.stops(g, tok, name)          → { [id] = true, … }, the ids an answer ends at (see M.stops)

local util = require("luamemo.util")

local M = {}

-- A template's literal default system turn: the plain words of the first place `pattern` matches with a literal text
-- (its last capture), or nil. Only a literal text counts — words with no markup, quote, Jinja brace, `+` or line
-- break; one built from the messages is not a default (Qwen 2.5's template has that one first, then its default).
-- The template is a downloaded file's, of any length: a pattern's text stops at the first character no literal has, so
-- that no opening is searched to the template's end for a close that never comes (4,000 of them took 3 seconds).
local function literal_system(tmpl, pattern)
    for a, b in tmpl:gmatch(pattern) do
        local s = util.trim(b or a)
        if s ~= "" and not s:find("[{}'\"<>+\\\n]") then return s end
    end
end

-- A template writes a line break in a string either as one or as the `\n` escape: `s` both ways (each line break of
-- the first spelt `\n` in the second).
local function both_breaks(s)
    return { s, (s:gsub("\n", "\\n")) }
end

-- The chat formats luamemo can write, each as the text before and after a user's turn (the second ends by opening
-- the model's turn). `mark` is the marker that identifies the format in a model's chat template; the list is in the
-- order they are tried (Gemma 4's template is told apart first). `system` wraps a system turn, in the formats whose
-- templates insert a default one when none is given, and `default_system(tmpl)` finds that default's text
-- (M.system_of_template): ChatML's (SmolLM2's, Qwen 2.5's) as a literal `<|im_start|>system` turn; Granite's — whose
-- template always writes one — as the literal its `default_system_message` is set to. `ends`: the markers that end
-- the model's turn or its text in that format (M.stops).
local MARKUPS = {
    { name = "gemma4", mark = "<|turn>",         open = "<|turn>user\n",         close = "<turn|>\n<|turn>model\n",
      ends = { "<turn|>", "<eos>" } },
    { name = "gemma",  mark = "<start_of_turn>", open = "<start_of_turn>user\n", close = "<end_of_turn>\n<start_of_turn>model\n",
      ends = { "<end_of_turn>", "<eos>" } },
    { name = "chatml", mark = "<|im_start|>",    open = "<|im_start|>user\n",    close = "<|im_end|>\n<|im_start|>assistant\n",
      ends = { "<|im_end|>", "<|endoftext|>" },
      system = { "<|im_start|>system\n", "<|im_end|>\n" },
      default_system = function(tmpl)
          for _, head in ipairs(both_breaks("<|im_start|>system\n")) do
              local s = literal_system(tmpl, head:gsub("%p", "%%%0") .. "([^<]-)<|im_end|>")
              if s then return s end
          end
      end },
    { name = "granite", mark = "<|start_of_role|>", open = "<|start_of_role|>user<|end_of_role|>",
      close = "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
      ends = { "<|end_of_text|>" },
      system = { "<|start_of_role|>system<|end_of_role|>", "<|end_of_text|>\n" },
      default_system = function(tmpl)
          if not tmpl:find("<|start_of_role|>system<|end_of_role|>", 1, true) then return nil end
          -- (the quoted text must end the value — a `%}` or `-%}`, a `,` or `)` after it; `'…' + strftime_now(…)`
          -- or `'…' ~ today` is built, and its first piece alone would be a system turn cut off mid-sentence)
          return literal_system(tmpl, "default_system_message%s*=%s*(['\"])([^'\"\n]-)%1%s*[,)%%%-]")
      end },
}
local BY_NAME = {}
for _, m in ipairs(MARKUPS) do BY_NAME[m.name] = m end

--- What a template opens a model's answer with when thinking is off, `<think>`, an empty line, `</think>`, a blank
--- line: Qwen3.5's does so by default, Qwen3's when told `enable_thinking=false`. luamemo always wants the answer
--- itself, so a template that holds this block gets it after the model's turn opens (M.opening_of_template).
M.NO_THINKING = "<think>\n\n</think>\n\n"

--- The format names, in the order they are tried ("gemma4", "gemma", "chatml", "granite").
function M.markups()
    local out = {}
    for i, m in ipairs(MARKUPS) do out[i] = m.name end
    return out
end

local NAMES = table.concat(M.markups(), ", ")
local UNKNOWN = "set MEMO_GEN_MARKUP (" .. NAMES .. ") to the format the model was trained on"

--- `text` as a user turn in the model's own format (`markup`: a name M.markup_of_template answers — "gemma4", Gemma
--- 4's `<|turn>` turns; "gemma", Gemma 1–3's `<start_of_turn>`; "chatml", `<|im_start|>` turns; "granite", Granite's
--- `<|start_of_role|>` turns), to be tokenized with special tokens parsed (as the GGUF runtime and the own engine do).
--- An unknown name is an error: a guess sends the model markers it was never trained on, and it answers nonsense.
--- Because special tokens are parsed, a control marker inside `text` (a stored memory, a user's turn) would be read
--- as one and could close the turn and write the model's own: every `<…>` tag-looking token in it is defanged first
--- (`< …>`; a token has no space in it, so `<|"|>` and `<|im_end|>` are ones and `<a href="…">` is not), and a NUL
--- is dropped (the GGUF runtime's prompt is a C string: it would end there, cutting off the closing markup).
--- `defaults` (optional): what the model's template writes when it is given nothing else — `system`, a system turn
--- first (M.system_of_template's text, which holds no marker by construction; only in a format with system turns),
--- and `opening`, the start of the model's answer (M.NO_THINKING, M.opening_of_template).
function M.wrap(text, markup, defaults)
    local m = BY_NAME[markup]
    if not m then error("chat.wrap: unknown chat format " .. tostring(markup) .. " (" .. NAMES .. ")", 2) end
    local system, opening = defaults and defaults.system, defaults and defaults.opening
    if system and not m.system then error("chat.wrap: the " .. markup .. " format has no system turn", 2) end
    if opening and opening ~= M.NO_THINKING then error("chat.wrap: an answer opens only with chat.NO_THINKING", 2) end
    local body = (tostring(text):gsub("%z", ""):gsub("<([^<>%s]+>)", "< %1"))
    local head = system and (m.system[1] .. system .. m.system[2]) or ""
    return head .. m.open .. body .. m.close .. (opening or "")
end

--- The format a chat template is written in: its name, or nil and why (no template, or one luamemo can't write).
function M.markup_of_template(tmpl)
    if type(tmpl) ~= "string" or tmpl == "" then return nil, "the model has no chat template: " .. UNKNOWN end
    for _, m in ipairs(MARKUPS) do
        if tmpl:find(m.mark, 1, true) then return m.name end
    end
    return nil, "the model's chat template is in a format luamemo can't write: " .. UNKNOWN
end

--- The system turn a chat template writes when it is given none → its text | nil: in ChatML, a literal
--- `<|im_start|>system` turn (SmolLM2's "You are a helpful AI assistant named SmolLM …", Qwen 2.5's "You are Qwen …");
--- in Granite's format, the literal its `default_system_message` is set to ("You are a helpful assistant. …"). The
--- model only ever saw prompts that start with it, and without it a small one loses the task (SmolLM2-360M summarized
--- the instructions instead of the notes: 6 % of the notes' facts kept against 33 % with it, plan Phase 3.1). Only a
--- literal text counts; one built from the messages (or from today's date) is not a default.
function M.system_of_template(tmpl)
    local name = M.markup_of_template(tmpl)
    local m = name and BY_NAME[name]
    return m and m.default_system and m.default_system(tmpl) or nil
end

--- How a chat template opens the model's answer when thinking is off → M.NO_THINKING | nil: when the template holds
--- that empty `<think>` block (written with real line breaks or its `\n` escapes), the model was trained to answer
--- after it — Qwen3.5-0.8B, given luamemo's prompt without it, wrote the block itself before its answer (plan Phase 4.1).
function M.opening_of_template(tmpl)
    if type(tmpl) ~= "string" then return nil end
    for _, block in ipairs(both_breaks(M.NO_THINKING)) do
        if tmpl:find(block, 1, true) then return M.NO_THINKING end
    end
end

--- A template's format, all at once → { name, how (as memo doctor prints it), defaults (for M.wrap: system, opening;
--- nil when the template writes neither) } | nil, why.
function M.of_template(tmpl)
    local name, why = M.markup_of_template(tmpl)
    if not name then return nil, why end
    local system, opening = M.system_of_template(tmpl), M.opening_of_template(tmpl)
    return { name = name, how = "the model's chat template" .. (system and ", with its default system turn" or "")
                 .. (opening and ", thinking off" or ""),
             defaults = (system or opening) and { system = system, opening = opening } or nil }
end

--- The token ids a model's answer ends at, from the file, never a marker fixed in the engine (plan 6.5, S17) →
--- { [id] = true, … }. `g`: the open GGUF (luamemo.nn.gguf); `tok`: its tokenizer (luamemo.nn.bpe, for its tokens'
--- texts and types); `name`: the chat format (chat.markup_of_template's). They are the ids the metadata names as
--- an end — tokenizer.ggml.eos_token_id, eot_token_id, eom_token_id — and the format's own end markers (`ends`:
--- ChatML's <|im_end|> and <|endoftext|>, Gemma's <end_of_turn> and <eos>, …) where the vocabulary has them as
--- control tokens. On the 11 local chat models whose format luamemo writes (SmolLM2, Gemma 3 and 4, Granite 4, LFM2.5,
--- Qwen 2.5, 3 and 3.5; plan 6.5) this is a subset of what llama.cpp stops at that holds the format's turn end
--- and the file's eos on every one of them. llama.cpp also stops at FIM and repository markers, at a plain-text or
--- user-defined "</s>" and at Gemma 4's <|tool_response>, by lists of texts in its own code.
function M.stops(g, tok, name)
    local m = BY_NAME[name]
    if not m then error("chat.stops: unknown chat format " .. tostring(name) .. " (" .. NAMES .. ")", 2) end
    local out = {}
    for _, key in ipairs({ "eos", "eot", "eom" }) do
        local v = g:token_id("tokenizer.ggml." .. key .. "_token_id", tok.n_vocab)   -- (one that is no id: no stop)
        if v then out[v] = true end
    end
    for _, text in ipairs(m.ends) do
        local id = tok:id(text)
        if id and tok:is_control(id) then out[id] = true end
    end
    return out
end

return M
