-- eval/nn/safetensors_write.lua — safetensors files written by luamemo's own tools: eval/release/static_copy.lua
-- (the listed copies of a static model) and the tests (H.safetensors, H.static_model; eval/tests/test_nn_spbpe.lua, with
-- metadata), as eval/nn/gguf_write.lua is for GGUF. The header lists the tensors in the order given and is padded with
-- spaces to a multiple of 8 bytes, as the format's writers do, so the same tensors give the same bytes on every machine.
--
--   W.bytes(tensors[, metadata])
--                        tensors: { { name, dtype, shape = { … }, bytes }, … }, metadata: { name = text } (the file's
--                        __metadata__, written first, by name) → the file's bytes
--   W.raw(header, data)  a header string written as is (a hostile file: anything), its length before it as 8 bytes
--                        little-endian, data after it → the file's bytes

local quoted = require("luamemo.vendor.dkjson").quotestring

local W = {}

function W.raw(header, data)
    local len, le = #header, {}
    for i = 1, 8 do le[i] = string.char(len % 256); len = math.floor(len / 256) end
    return table.concat(le) .. header .. (data or "")
end

function W.bytes(tensors, metadata)
    local parts, offset, data = {}, 0, {}
    if metadata then
        local names, entries = {}, {}
        for name in pairs(metadata) do names[#names + 1] = name end
        table.sort(names)
        for i, name in ipairs(names) do entries[i] = quoted(name) .. ":" .. quoted(metadata[name]) end
        parts[1] = '"__metadata__":{' .. table.concat(entries, ",") .. "}"
    end
    for _, x in ipairs(tensors) do
        parts[#parts + 1] = ('"%s":{"dtype":"%s","shape":[%s],"data_offsets":[%d,%d]}'):format(x.name, x.dtype,
            table.concat(x.shape, ","), offset, offset + #x.bytes)
        offset = offset + #x.bytes
        data[#data + 1] = x.bytes
    end
    local header = "{" .. table.concat(parts, ",") .. "}"
    return W.raw(header .. (" "):rep((8 - #header % 8) % 8), table.concat(data))
end

return W
