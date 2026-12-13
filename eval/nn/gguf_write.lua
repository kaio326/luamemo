-- eval/nn/gguf_write.lua — a GGUF file's bytes, written by tests (H.gguf) and by the dev fixture generators
-- (eval/nn/gen_bpe_fixture.lua); never shipped. It writes what it is told, broken values included: hostile files for
-- luamemo.nn.gguf's tests are made with it.
--
--   require("eval.nn.gguf_write").bytes(spec) → string
--   spec.kv      = list of { key, type, value }: type "u8" … "f64", "bool", "string"; { key, "array", elemtype, list };
--                  or { key, ID, raw_bytes } (a number: that value type id, the bytes written as they are)
--   spec.tensors = list of { name, dims (the row first), type (a ggml type id), data (its bytes), offset (optional:
--                  the offset written; the data is laid out at the right one whatever is written) }
--   spec.magic, spec.version, spec.n_kv, spec.n_tensors: written instead of the real ones when given.
-- The data section starts at the next multiple of general.alignment (when kv sets it as a u32; else 32), and each
-- tensor's data is padded to it, as llama.cpp writes.

local ffi = require("luamemo.native.loader").ffi

local M = {}

local VT = { u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5, f32 = 6, bool = 7, string = 8, array = 9,
             u64 = 10, i64 = 11, f64 = 12 }
local CT = { u8 = "uint8_t", i8 = "int8_t", u16 = "uint16_t", i16 = "int16_t", u32 = "uint32_t", i32 = "int32_t",
             f32 = "float", bool = "uint8_t", u64 = "uint64_t", i64 = "int64_t", f64 = "double" }

local function scalar(ty, v)
    if ty == "bool" then v = v and 1 or 0 end
    local ct = CT[ty]
    return ffi.string(ffi.new(ct .. "[1]", v), ffi.sizeof(ct))
end

local function u64(v) return ffi.string(ffi.cast("const char *", ffi.new("uint64_t[1]", v)), 8) end
local function str(s) return u64(#s) .. s end

function M.bytes(spec)
    local out = { spec.magic or "GGUF", scalar("u32", spec.version or 3),
                  u64(spec.n_tensors or #(spec.tensors or {})), u64(spec.n_kv or #(spec.kv or {})) }
    local alignment = 32
    for _, e in ipairs(spec.kv or {}) do
        local key, ty = e[1], e[2]
        if key == "general.alignment" and ty == "u32" then alignment = e[3] end
        out[#out + 1] = str(key)
        if type(ty) == "number" then
            out[#out + 1] = scalar("u32", ty) .. e[3]
        elseif ty == "string" then
            out[#out + 1] = scalar("u32", 8) .. str(e[3])
        elseif ty == "array" then
            local et, list = e[3], e[4]
            out[#out + 1] = scalar("u32", 9) .. scalar("u32", VT[et]) .. u64(#list)
            for _, v in ipairs(list) do out[#out + 1] = et == "string" and str(v) or scalar(et, v) end
        else
            out[#out + 1] = scalar("u32", VT[ty]) .. scalar(ty, e[3])
        end
    end
    local data, at = {}, 0
    for _, t in ipairs(spec.tensors or {}) do
        out[#out + 1] = str(t.name) .. scalar("u32", #t.dims)
        for _, d in ipairs(t.dims) do out[#out + 1] = u64(d) end
        out[#out + 1] = scalar("u32", t.type) .. u64(t.offset or at)
        local pad = (alignment - #t.data % alignment) % alignment
        data[#data + 1] = t.data .. ("\0"):rep(pad)
        at = at + #t.data + pad
    end
    local head = table.concat(out)
    return head .. ("\0"):rep((alignment - #head % alignment) % alignment) .. table.concat(data)
end

return M
