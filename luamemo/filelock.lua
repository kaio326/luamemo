-- luamemo.filelock
--
-- A lock that ends with the process that holds it: an flock(2) on a file, held on a descriptor. The kernel releases it
-- when the process ends, however it ends, so there is no stale lock to take over, no timestamp to judge, and no way for
-- two to hold it (unlike a lock directory, which a crashed run leaves behind). Used by luamemo.maintenance (one
-- `memo maintain` per database), luamemo.index (one process at a time changes a database's code maps) and luamemo.models
-- (one `memo model install` at a time).
--
--   take(path, {children}) → a handle | nil (held: by another process, or by this one) | nil, why (the file cannot be made
--                   or opened). children: the processes this one starts hold it too, so it ends with the last of them (a
--                   download goes on writing when only the process that started it is killed)
--   release(handle) let go
--   cloexec(fd)     keep a descriptor from the processes this one starts → true | false

local util = require("luamemo.util")

local M = {}

local ffi
do
    local ok, lib = pcall(require, "ffi")
    if ok and pcall(lib.cdef, "int open(const char *path, int flags, ...); int close(int fd); int flock(int fd, int operation);"
        .. " int fcntl(int fd, int cmd, ...);") then ffi = lib end
end
local O_RDWR, LOCK_EX_NB, F_SETFD, FD_CLOEXEC = 2, 2 + 4, 2, 1   -- (the same numbers on Linux and macOS)

function M.cloexec(fd)
    if not ffi or fd < 0 then return false end
    return ffi.C.fcntl(fd, F_SETFD, ffi.cast("int", FD_CLOEXEC)) == 0   -- (variadic: the flag goes in as an int)
end

function M.take(path, opts)
    local function cannot() return nil, "the lock file " .. path .. " cannot be created or opened" end
    if not ffi then return cannot() end   -- (luamemo's database needs the FFI anyway)
    local f = util.with_umask("077", io.open, path, "a")   -- private, like the database; just to be there to open
    if not f then return cannot() end
    f:close()
    local fd = ffi.C.open(path, O_RDWR)
    if fd < 0 then return cannot() end
    -- (unless asked for, a child this process starts must not keep the lock alive after it is gone)
    if not (opts and opts.children) then M.cloexec(fd) end
    if ffi.C.flock(fd, LOCK_EX_NB) ~= 0 then ffi.C.close(fd); return nil end
    return fd
end

function M.release(fd) ffi.C.close(fd) end

return M
