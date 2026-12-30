-- luamemo.nn.mapfile — a file mapped read-only into memory (mmap), so a model's weights are paged in when they are
-- touched instead of read whole: a 30 MB static embedder is ready in milliseconds and costs almost no memory until
-- it is used (plan Phase 5.1, the spike's E4).
--
--   local map, err = mapfile.open(path)   → { ptr = const uint8_t*, size = bytes } | nil, why
--   map:range(offset, length)             → a pointer to [offset, offset+length) | nil, why (never past the end)
--   map:random(offset, length)            → advice to the system: that part is read here and there, don't read ahead
--   map:close()                           → unmaps (also done when the map is collected); idempotent
--
-- What it refuses, before any pointer exists: a path that is not a readable file (a directory, a FIFO — opened
-- without blocking — or a socket fails a one-byte read), an empty file (nothing to map), a big-endian host (every
-- format read through this is little-endian), and a size a Lua number cannot hold exactly.
--
-- A file replaced IN PLACE while it is mapped (truncated, rewritten) can raise SIGBUS on the next read of a page
-- that is gone: install a model by writing a new file and renaming it over the old one (a new inode; the mapping
-- keeps the old one), never by truncating it. `memo model install` does it that way (plan Phase 5.4).

local ffi = require("luamemo.native.loader").ffi
if not ffi then error("luamemo.nn.mapfile needs LuaJIT's FFI") end

pcall(ffi.cdef, [[
    int   open(const char *path, int flags, ...);
    int   close(int fd);
    long  pread(int fd, void *buf, size_t count, long offset);
    long  lseek(int fd, long offset, int whence);
    void *mmap(void *addr, size_t length, int prot, int flags, int fd, long offset);
    int   munmap(void *addr, size_t length);
    char *strerror(int errnum);
]])
pcall(ffi.cdef, "int madvise(void *addr, size_t length, int advice); int getpagesize(void);")
local C = ffi.C
local MADV_RANDOM = 1   -- (Linux and macOS alike)

local M = {}

local O_RDONLY, PROT_READ, MAP_PRIVATE, SEEK_END = 0, 1, 2, 2
-- (a FIFO opened for reading blocks until a writer comes: opened non-blocking, it is refused by its missing size)
local O_NONBLOCK = ffi.os == "OSX" and 0x0004 or 0x0800
local MAP_FAILED = ffi.cast("void *", -1)
local EXACT = 2 ^ 53   -- (sizes and offsets are Lua numbers: exact below this)

local function why(what, path)
    local e = ffi.errno()
    return ("%s %s: %s"):format(what, path, ffi.string(C.strerror(e)))
end

local Map = {}
Map.__index = Map

--- A pointer to `length` bytes at `offset` → const uint8_t* | nil, why. Every caller asks through here, so no read
--- can start before the mapping or end past it: offset and length are whole numbers ≥ 0 with offset + length ≤ size.
function Map:range(offset, length)
    if not self.ptr then return nil, "mapfile: closed" end
    if type(offset) ~= "number" or type(length) ~= "number" or offset ~= math.floor(offset)
        or length ~= math.floor(length) or offset < 0 or length < 0 or offset + length > self.size then
        return nil, ("mapfile: bytes %s+%s are not inside the file (%d bytes)"):format(tostring(offset), tostring(length), self.size)
    end
    return self.ptr + offset
end

--- Advice: `length` bytes at `offset` are read a little at a time, all over (a table looked up by row), so a read should
--- bring in only the pages it touches, not the ones after them. Nothing depends on it: a system that refuses reads
--- ahead as before. → true | nil, why (a range outside the file).
function Map:random(offset, length)
    local p, err = self:range(offset, length)
    if not p then return nil, err end
    local page = C.getpagesize()
    local skip = (page - offset % page) % page   -- (whole pages only: the first may hold what comes before the range)
    if length > skip then C.madvise(ffi.cast("void *", p + skip), length - skip, MADV_RANDOM) end
    return true
end

function Map:close()
    if self.ptr then
        local p = self._base
        self.ptr, self._base = nil, nil
        ffi.gc(p, nil)
        C.munmap(p, self.size)
    end
end

--- Map `path` read-only → a map | nil, why.
function M.open(path)
    if type(path) ~= "string" or path == "" then return nil, "mapfile: a path is required" end
    if ffi.abi("be") then return nil, "mapfile: a big-endian host can't read these little-endian files" end
    local fd = C.open(path, O_RDONLY + O_NONBLOCK)
    if fd < 0 then return nil, why("mapfile: can't open", path) end
    -- (one byte read where it starts: a directory, a FIFO or a socket refuses, with the system's own reason —
    -- lseek alone would size a directory as huge)
    if C.pread(fd, ffi.new("uint8_t[1]"), 1, 0) < 0 then
        local err = why("mapfile: can't read", path)
        C.close(fd)
        return nil, err
    end
    local size = tonumber(C.lseek(fd, 0, SEEK_END))
    if size < 0 then
        local err = why("mapfile: can't size", path)
        C.close(fd)
        return nil, err
    end
    if size == 0 then C.close(fd); return nil, "mapfile: " .. path .. " is empty" end
    if size >= EXACT then C.close(fd); return nil, "mapfile: " .. path .. " is too large" end
    local base = C.mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0)
    local err = base == MAP_FAILED and why("mapfile: can't map", path) or nil
    C.close(fd)   -- (the mapping keeps the file; the descriptor is not needed)
    if err then return nil, err end
    ffi.gc(base, function(p) C.munmap(p, size) end)
    return setmetatable({ _base = base, ptr = ffi.cast("const uint8_t *", base), size = size }, Map)
end

return M
