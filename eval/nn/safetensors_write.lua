-- eval/nn/safetensors_write.lua — safetensors files written by luamemo's own tools: eval/release/static_copy.lua
-- (the listed copies of a static model) and the tests (H.safetensors, H.static_model; eval/tests/test_nn_spbpe.lua, with
-- metadata), as eval/nn/gguf_write.lua is for GGUF. The header lists the tensors in the order given and is padded with
-- spaces to a multiple of 8 bytes, as the format's writers do, so the same tensors give the same bytes on every machine.
--
--   W.bytes(tensors[, metadata])
--                        tensors: { { name, dtype, shape = { … }, bytes }, … }, metadata: { name = text } (the file's
--                        __metadata__, written first, by name) → the file's bytes
--   W.header(tensors[, metadata[, align]])
--                        only what comes before the data, for a file too large to hold (a tensor then gives its size
--                        instead of its bytes): the data starts at a multiple of align bytes (8)
--   W.raw(header, data)  a header string written as is (a hostile file: anything), its length before it as 8 bytes
--                        little-endian, data after it → the file's bytes

local json = require("luamemo.json")

local W = {}

function W.raw(header, data)
    local len, le = #header, {}
    for i = 1, 8 do le[i] = string.char(len % 256); len = math.floor(len / 256) end
    return table.concat(le) .. header .. (data or "")
end

function W.header(tensors, metadata, align)
    local parts, offset = {}, 0
    if metadata then parts[1] = '"__metadata__":' .. json.encode(metadata, true) end
    for _, x in ipairs(tensors) do
        local size = x.size or #x.bytes
        parts[#parts + 1] = ('"%s":{"dtype":"%s","shape":[%s],"data_offsets":[%.0f,%.0f]}'):format(x.name, x.dtype,
            table.concat(x.shape, ","), offset, offset + size)
        offset = offset + size
    end
    local header = "{" .. table.concat(parts, ",") .. "}"
    return W.raw(header .. (" "):rep(-(8 + #header) % (align or 8)))
end

function W.bytes(tensors, metadata)
    local data = {}
    for i, x in ipairs(tensors) do data[i] = x.bytes end
    return W.header(tensors, metadata) .. table.concat(data)
end

return W
