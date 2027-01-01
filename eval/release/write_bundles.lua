-- eval/release/write_bundles.lua VERSION DIR [OUT] — luamemo/native/prebuilt_sums.lua (or OUT) for a release, from the
-- archives eval/release/gguf_bundle.sh and nnkern_bundle.sh built (DIR/*.tar.gz.sha256).
-- Development / CI only: the release workflow runs it in the commit the tag points to.

local version, dir, out_path = arg[1], arg[2], arg[3] or "luamemo/native/prebuilt_sums.lua"
if not (version and version:match("^%d+%.%d+%.%d+$") and dir) then
    io.stderr:write("usage: luajit eval/release/write_bundles.lua VERSION DIR [OUT]\n"); os.exit(2)
end
local KINDS, rows = { "gguf", "nnkern" }, {}
for _, kind in ipairs(KINDS) do rows[kind] = {} end
local p = assert(io.popen(("ls %q/*.tar.gz.sha256 2>/dev/null | LC_ALL=C sort"):format(dir)))
for path in p:lines() do
    local f = assert(io.open(path)); local line = f:read("*l") or ""; f:close()
    local sum, asset = line:match("^(%x+)%s+(%S+)$")
    local kind, platform = (asset or ""):match("^luamemo%-(%l+)%-" .. version:gsub("%.", "%%.") .. "%-(.+)%.tar%.gz$")
    if not (sum and #sum == 64 and rows[kind]) then
        io.stderr:write("write_bundles: not an archive's checksum for ", version, ": ", path, "\n"); os.exit(1)
    end
    table.insert(rows[kind], ("        [%q] = { sha256 = %q, asset = %q },"):format(platform, sum:lower(), asset))
end
p:close()
local lines = {
    "-- luamemo.native.prebuilt_sums — the SHA-256 of each archive this release holds ready-built, written by",
    "-- eval/release/write_bundles.lua (luamemo.native.prebuilt checks a download against it). Used only when `version` is",
    "-- luamemo.VERSION.",
    "return {",
    ("    version = %q,"):format(version),
}
for _, kind in ipairs(KINDS) do
    if #rows[kind] == 0 then
        io.stderr:write("write_bundles: no luamemo-", kind, "-", version, "-*.tar.gz.sha256 in ", dir, "\n"); os.exit(1)
    end
    lines[#lines + 1] = ("    %s = {\n%s\n    },"):format(kind, table.concat(rows[kind], "\n"))
end
lines[#lines + 1] = "}\n"
local out = table.concat(lines, "\n")
local f = assert(io.open(out_path, "w")); f:write(out); f:close()
io.write(out)
