-- eval/release/static_copy.lua — make a smaller copy of a listed static model (plan 6.9, owner 2026-12-12): the folder
-- a listed "-f16" or "-q8" model is, before eval/release/model_assets.lua stages it. Deterministic: the same source
-- gives the same bytes, so the SHA-256s in luamemo/models.lua can be checked by anyone who runs it again.
--
--   luajit eval/release/static_copy.lua NAME FORMAT SRC_DIR OUT_DIR
--     NAME     the listed F32 model the copy is made from (luamemo.models.LIST; e.g. potion-base-8M)
--     FORMAT   f16 — the "embeddings" table as F16, each value rounded to the nearest half (ties to even); a value that
--                    rounds past the largest half, ±65504 (|v| ≥ 65520), is refused, not made infinite
--              q8  — luamemo's 8-bit form: "scales", one F32 per row (the row's largest magnitude / 127, rounded to
--                    a float), and "embeddings" as I8, each value / its row's scale rounded to the nearest whole
--                    number (halves away from zero), within ±127; a value is byte × scale
--     SRC_DIR  a folder with its files (checked against the listing: sizes and SHA-256s)
--     OUT_DIR  where the copy is written (created; must not exist yet): model.safetensors, tokenizer.wordpiece
--              (tokenizer.json in luamemo's compact form, luamemo.nn.wordpiece.compact), config.json (copied)
--   Prints each file's size and SHA-256 (what the listing of the copy pins). Exit: 0 written · 1 refused (nothing
--   left behind) · 2 usage.

package.path = "./?.lua;./?/init.lua;" .. package.path
local ffi = require("luamemo.native.loader").ffi
local models = require("luamemo.models")
local util = require("luamemo.util")
local safetensors = require("luamemo.nn.safetensors")
local wordpiece = require("luamemo.nn.wordpiece")
local floats = require("luamemo.native.floats")
local bits_to_f16 = require("luamemo.nn.kernels_pure").bits_to_f16

local name, format, src, out = arg[1], arg[2], arg[3], arg[4]
if not (name and format and src and out) then
    io.stderr:write("usage: luajit eval/release/static_copy.lua NAME f16|q8 SRC_DIR OUT_DIR\n")
    os.exit(2)
end
if format ~= "f16" and format ~= "q8" then
    io.stderr:write(("static_copy: FORMAT is f16 or q8, not %s\n"):format(format))
    os.exit(2)
end
local e = models.get(name)
if not e or e.kind ~= "static" then
    io.stderr:write(("%s is not a static model luamemo lists (%s)\n"):format(name, models.names("static")))
    os.exit(2)
end
local function refuse(why) io.stderr:write("static_copy: ", why, "; nothing written\n"); os.exit(1) end

local ok, why = models.check(e, src, { verify = true })
if not ok then refuse(why) end
if util.exists(out) then refuse(out .. " exists already") end

local w = assert(safetensors.open(src .. "/model.safetensors"))
local t = assert(w:tensor("embeddings"))
if t.dtype ~= "F32" or #t.shape ~= 2 then refuse("its \"embeddings\" is not an F32 table of rows") end
local nrows, dim = t.shape[1], t.shape[2]
local n = nrows * dim
local b = ffi.cast("const uint32_t *", t.ptr)
for i = 0, n - 1 do
    if floats.nonfinite32(b[i]) then refuse(("value %d is not a finite number"):format(i)) end
end

local file_bytes = require("eval.nn.safetensors_write").bytes   -- (the tensors in the order given)

local table_bytes
if format == "f16" then
    local h = ffi.new("uint16_t[?]", n)
    for i = 0, n - 1 do
        local v = bits_to_f16(tonumber(b[i]))
        if floats.nonfinite16(v) then refuse(("value %d is beyond what a half can hold"):format(i)) end
        h[i] = v
    end
    table_bytes = file_bytes({ { name = "embeddings", dtype = "F16", shape = { nrows, dim }, bytes = ffi.string(h, 2 * n) } })
else
    local scales, q = ffi.new("float[?]", nrows), ffi.new("int8_t[?]", n)
    local from_bits, floor = floats.from_bits, math.floor
    for r = 0, nrows - 1 do
        local base, amax = r * dim, 0
        for j = 0, dim - 1 do
            local v = from_bits(tonumber(b[base + j]))
            if v < 0 then v = -v end
            if v > amax then amax = v end
        end
        scales[r] = amax / 127            -- (stored as a float: the scale a reader multiplies by)
        local s = scales[r]
        for j = 0, dim - 1 do
            local x = 0
            if s > 0 then
                local v = from_bits(tonumber(b[base + j])) / s
                x = v >= 0 and floor(v + 0.5) or -floor(-v + 0.5)
                if x > 127 then x = 127 elseif x < -127 then x = -127 end
            end
            q[base + j] = x
        end
    end
    table_bytes = file_bytes({
        { name = "scales", dtype = "F32", shape = { nrows }, bytes = ffi.string(scales, 4 * nrows) },
        { name = "embeddings", dtype = "I8", shape = { nrows, dim }, bytes = ffi.string(q, n) },
    })
end
w:close()

local tok, terr = wordpiece.load(src .. "/tokenizer.json")
if not tok then refuse(terr) end
local vocab, verr = wordpiece.compact(tok)
if not vocab then refuse(verr) end
local config = util.read_file(src .. "/config.json")
if not config then refuse("can't read config.json") end

assert(util.exec_ok(os.execute("mkdir -p " .. util.shell_quote(out))), "couldn't create " .. out)
local fetch = require("luamemo.fetch")
for _, f in ipairs({ { "model.safetensors", table_bytes }, { "tokenizer.wordpiece", vocab }, { "config.json", config } }) do
    local path = out .. "/" .. f[1]
    local fh = assert(io.open(path, "wb"))
    fh:write(f[2])
    fh:close()
    io.write(("%-20s %10d bytes  SHA-256 %s\n"):format(f[1], #f[2], fetch.sha256_file(path)))
end
