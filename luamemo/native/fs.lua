-- luamemo.native.fs
-- A folder's names and a file's contents, without starting a process and without waiting: for what is looked at before
-- every read of a memory (luamemo.rules), where a process costs more than all the rest.
--
--   names(dir)      → the names in a folder, sorted, "." and ".." left out | nil: not a folder, or not to be read
--   read(path, max) → a regular file's contents | nil, why (as util.read_file; also: it is no regular file)
--
-- read never waits: opening a FIFO blocks until someone writes to it, and a file's name in a project says nothing about
-- what it is. Where the C library's structures are not known here (M.native false), a shell does the same.

local ffi  = require("luamemo.native.loader").ffi
local util = require("luamemo.util")

local M = {}

-- What a directory entry's name is preceded by, and open(2)'s flags: only the systems whose headers these were read from
-- (glibc's for its three processors, Apple's). The flags are other numbers on some processors (MIPS, SPARC, …).
local SYSTEMS = {
    Linux = { dirent = "uint64_t ino; int64_t off; uint16_t reclen; uint8_t type; char name[1];",
              nonblock = 0x800, cloexec = 0x80000, arch = { x64 = true, arm64 = true, riscv64 = true } },
    OSX   = { dirent = "uint64_t ino; uint64_t off; uint16_t reclen; uint16_t namlen; uint8_t type; char name[1];",
              nonblock = 0x4, cloexec = 0x1000000, arch = { arm64 = true } },   -- (x64: other symbols, "$INODE64")
}
local system = SYSTEMS[ffi.os]
M.native = system ~= nil and system.arch[ffi.arch] == true and ffi.abi("64bit")

local dirent_ptr
if M.native then
    -- (one by one: a declaration made elsewhere first, in util or filelock, does not stop the others)
    for _, decl in ipairs({ "void *opendir(const char *name);", "int closedir(void *dir);", "void *readdir(void *dir);",
                            "int open(const char *path, int flags, ...);", "int close(int fd);",
                            "long read(int fd, void *buf, size_t count);", "long lseek(int fd, long offset, int whence);" }) do
        pcall(ffi.cdef, decl)
    end
    dirent_ptr = ffi.typeof("struct { " .. system.dirent .. " } *")
end

local function names_native(dir)
    local C = ffi.C
    local d = C.opendir(dir)
    if d == nil then return nil end
    local out = {}
    while true do
        local e = C.readdir(d)
        if e == nil then break end
        local name = ffi.string(ffi.cast(dirent_ptr, e).name)
        if name ~= "." and name ~= ".." then out[#out + 1] = name end
    end
    C.closedir(d)
    return out
end

local function names_shell(dir)
    local q = util.shell_quote(dir:gsub("/*$", "/"))
    local pipe = io.popen(("[ -d %s ] && find %s -mindepth 1 -maxdepth 1 -print0 2>/dev/null && printf '/\\0'"):format(q, q))
    local text = pipe and pipe:read("*a") or ""
    if pipe then pipe:close() end
    local out = {}
    for path in text:gmatch("(%Z+)%z") do out[#out + 1] = path:match("([^/]*)$") end
    if out[#out] ~= "" then return nil end   -- (the "/" at the end: the listing was not cut short)
    out[#out] = nil
    return out
end

function M.names(dir)
    if type(dir) ~= "string" or dir == "" then return nil end
    local out = (M.native and names_native or names_shell)(dir)
    if out then table.sort(out) end
    return out
end

local NOT_REGULAR = "it is not a regular file"
local SEEK_SET, SEEK_END = 0, 2

local function read_native(path, max)
    local C = ffi.C
    local fd = C.open(path, bit.bor(system.nonblock, system.cloexec))   -- (O_RDONLY is 0)
    if fd < 0 then return nil, "it can't be opened (error " .. ffi.errno() .. ")" end
    local function give_up(why) C.close(fd); return nil, why end
    -- (a FIFO, a socket or a terminal has no end to go to; a folder's is a number that means nothing: read says so)
    local size = tonumber(C.lseek(fd, 0, SEEK_END))
    if size < 0 or C.lseek(fd, 0, SEEK_SET) ~= 0 then return give_up(NOT_REGULAR) end
    if max and size > max and C.read(fd, ffi.new("char[1]"), 1) >= 0 then return give_up("larger than " .. max .. " bytes") end
    -- To its end, not to the size: it may have grown since, and a device such as /dev/zero has size 0 and no end.
    local limit = max or math.huge
    local room = 4096
    if size < 2 ^ 31 then room = math.max(room, size + 1) end
    local buf, parts, total = ffi.new("char[?]", room), {}, 0
    while true do
        local n = tonumber(C.read(fd, buf, room))
        if n < 0 then return give_up(NOT_REGULAR .. ", or can't be read (error " .. ffi.errno() .. ")") end
        if n == 0 then break end
        total = total + n
        if total > limit then return give_up("larger than " .. max .. " bytes") end
        parts[#parts + 1] = ffi.string(buf, n)
    end
    C.close(fd)
    return table.concat(parts)
end

local function read_shell(path, max)
    if not util.exec_ok(os.execute("test -f " .. util.shell_quote(path))) then return nil, NOT_REGULAR .. ", or not there" end
    return util.read_file(path, max)
end

function M.read(path, max)
    if type(path) ~= "string" or path == "" then return nil, "no path" end
    return (M.native and read_native or read_shell)(path, max)
end

M._shell = { names = names_shell, read = read_shell }   -- (tests: both ways give the same)

return M
