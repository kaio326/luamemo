-- luamemo.filelock
--
-- A lock that ends with the process that holds it: an flock(2) on a file, held on a descriptor. The kernel releases it
-- when the process ends, however it ends, so there is no stale lock to take over, no timestamp to judge, and no way for
-- two to hold it (unlike a lock directory, which a crashed run leaves behind). Used by luamemo.maintenance (one
-- `memo maintain` per database), luamemo.index (one process at a time changes a database's code maps),
-- luamemo.rules_sync (… its repositories' rules) and luamemo.models (one `memo model install` at a time).
--
--   take(path, {children}) → a handle | nil (held: by another process, or by this one) | nil, why (the file cannot be made
--                   or opened). children: the processes this one starts hold it too, so it ends with the last of them (a
--                   download goes on writing when only the process that started it is killed)
--   release(handle) let go
--   run(path, wait_s, on_wait, fn, ...) → true, fn's first two results | false (still held after wait_s seconds) | false, why
--                   fn(...) while holding it. wait_s nil: until it is free. on_wait(): called once if it has to wait. What
--                   fn raises is raised here, the lock released.
--   cloexec(fd)     keep a descriptor from the processes this one starts → true | false

local util = require("luamemo.util")

local M = {}

-- run's wait_s for a read, which does not wait for a writer: enough for another process that found nothing to do
M.READ_WAIT_S = 0.05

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

function M.run(path, wait_s, on_wait, fn, ...)
    local now = util.now_s
    local give_up = wait_s and now() + wait_s
    local lock, why = M.take(path)
    if not lock and not why and on_wait then on_wait() end
    while not lock and not why and not (give_up and now() >= give_up) do
        require("socket").sleep(give_up and 0.01 or 0.2)
        lock, why = M.take(path)
    end
    if not lock then return false, why end
    local ok, res, err = pcall(fn, ...)
    M.release(lock)
    if not ok then error(res, 0) end
    return true, res, err
end

return M
