-- eval/nn/gemma4_convert.lua — Google's Gemma 4 E2B "mobile" (the language part) into the one file luamemo.nn.gemma4 and
-- luamemo.nn.spbpe read (plan Phase 8.7). Dev only. The same input gives the same bytes.
--
--   luajit eval/nn/gemma4_convert.lua DIR OUT
--       DIR: model.safetensors, config.json, tokenizer.json and generation_config.json, as Google publishes them
--            (google/gemma-4-E2B-it-qat-mobile-transformers, revision dd693ff40353f057ca5f07e945ad867f4afbf2ec)
--       OUT: the file to write (1.9 GB; written as OUT.tmp, then renamed)

local dir = arg[0]:match("^(.*)/[^/]*$") or "."
package.path = ("%s/../../?.lua;%s/../../?/init.lua;"):format(dir, dir) .. package.path

local json = require("luamemo.json")
local safetensors = require("luamemo.nn.safetensors")
local write = require("eval.nn.gemma4_write")
local tables = require("eval.nn.spbpe_write").tables

local function fail(why) io.stderr:write("gemma4_convert: ", tostring(why), "\n"); os.exit(1) end
if #arg ~= 2 or arg[1]:sub(1, 1) == "-" then
    io.stderr:write("usage: luajit eval/nn/gemma4_convert.lua DIR OUT\n")
    os.exit(2)
end

local function read(name)
    local f, why = io.open(arg[1] .. "/" .. name, "rb")
    if not f then fail(why) end
    local text = f:read("*a")
    f:close()
    local t, no = json.decode(text)
    if type(t) ~= "table" then fail(name .. ": " .. tostring(no)) end
    return t
end

local config, marks = read("config.json"), read("generation_config.json")
local w, why = safetensors.open(arg[1] .. "/model.safetensors")
if not w then fail(why) end
local entries, metadata = write.convert(w, config)
if not entries then fail(metadata) end
local tok, tok_meta = tables(read("tokenizer.json"), { ends = marks.eos_token_id, bos = marks.bos_token_id })
if not tok then fail(tok_meta) end
metadata.tokenizer = tok_meta.tokenizer
local size, no = write.save(arg[2], entries, metadata, tok)
if not size then fail(no) end
print(("%s: %.0f bytes"):format(arg[2], size))
