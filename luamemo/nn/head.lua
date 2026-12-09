-- luamemo.nn.head — a small classifier on frozen vectors (plan Phase 5.5): multinomial logistic regression trained by
-- stochastic gradient descent with L2, in pure Lua over FFI arrays (a training step allocates nothing). Targets are
-- soft — a probability per class, e.g. how a text's raters split — so a class's probability can mean "how many people
-- would say so". A temperature, fitted on held-out data, makes "confident" mean what it says.
--
-- Its weights mean something only in the embedding space they were trained in: the head carries that space's
-- signature (luamemo.federation.common.embedder_sig), and loading it for another space is refused — retrain instead.
--
--   local X = head.matrix(n, dim)            head.set_row(X, i, vec)          (rows 1..n; float)
--   local Y = head.matrix(n, #classes)       head.set_row(Y, i, probs)        (each row sums to 1)
--   local h = head.new({ classes = { "negative", "neutral", "positive" }, dim = 256, embedder_sig = sig })
--   head.train(h, X, Y, { epochs, lr, decay, l2, seed, rows })  → { epochs, seconds, loss }
--   head.fit_temperature(h, X, Y, rows)      → temperature (and sets it)
--   h:probs(vec) → { p1, p2, … } (class order), h:label(vec) → the most probable class's name, its probability
--   head.encode(h) → JSON text            head.decode(text, embedder_sig) → head | nil, why
--   head.save(h, path) → true | nil, why  head.load(path, embedder_sig) → head | nil, why
--
-- decode / load check every value before it is used (a file is data, and may be hostile): format and version, 2..64
-- distinct class names, a whole dimension 1..8192, exactly classes × (dim + 1) finite weights, a finite temperature
-- in (0, 100], the signature — and they refuse a head of another embedding space.

local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local util = require("luamemo.util")

local M = {}

M.FORMAT, M.VERSION = "luamemo-head", 1
M.MAX_CLASSES, M.MAX_DIM = 64, 8192
M.MAX_FILE = 64 * 1024 * 1024
-- (chosen on the sentiment data's dev split, plan 5.5: unit-length vectors of 256 dimensions, 20,000 rows — rates of
-- 0.02–0.1 are level from 10 epochs on; 0.5 cost 0.6 points of accuracy and a higher cross-entropy)
M.DEFAULTS = { epochs = 10, lr = 0.1, decay = 0.9, l2 = 1e-5, seed = 1 }

--- A matrix of n rows × cols floats, zeroed: { n, cols, data }.
function M.matrix(n, cols)
    assert(n >= 1 and cols >= 1 and n == math.floor(n) and cols == math.floor(cols), "matrix: whole sizes ≥ 1")
    return { n = n, cols = cols, data = ffi.new("float[?]", n * cols) }
end

--- Row i (1..n) of a matrix ← a Lua array of cols numbers.
function M.set_row(m, i, values)
    assert(i >= 1 and i <= m.n and #values == m.cols, "set_row: row or width out of range")
    local base = (i - 1) * m.cols
    for j = 1, m.cols do m.data[base + j - 1] = values[j] end
end

local Head = {}
Head.__index = Head

local function check_classes(classes)
    if type(classes) ~= "table" or #classes < 2 or #classes > M.MAX_CLASSES then
        return nil, ("head: 2 to %d classes"):format(M.MAX_CLASSES)
    end
    local seen = {}
    for i = 1, #classes do
        local c = classes[i]
        if type(c) ~= "string" or c == "" or seen[c] then return nil, "head: class names must be distinct, non-empty text" end
        seen[c] = true
    end
    return true
end

local function whole(v, lo, hi) return type(v) == "number" and v == math.floor(v) and v >= lo and v <= hi end

local function build(classes, dim, sig, temperature)
    local C = #classes
    local copy = {}
    for i = 1, C do copy[i] = classes[i] end
    return setmetatable({
        classes = copy, dim = dim, embedder_sig = sig, temperature = temperature or 1, meta = {},
        w = ffi.new("double[?]", C * (dim + 1)),   -- class c's bias at c·(dim+1), its weights after it
        s = ffi.new("double[?]", C),               -- scratch: a row's scores, then probabilities
        x = ffi.new("float[?]", dim),              -- scratch: a Lua vector copied in
    }, Head)
end

--- A new head, every weight 0 (every class equally likely). opts: classes, dim, embedder_sig.
function M.new(opts)
    opts = opts or {}
    local ok, why = check_classes(opts.classes)
    if not ok then error(why, 2) end
    if not whole(opts.dim, 1, M.MAX_DIM) then error(("head: dim must be a whole number 1..%d"):format(M.MAX_DIM), 2) end
    if type(opts.embedder_sig) ~= "string" or opts.embedder_sig == "" then
        error("head: embedder_sig is required (the embedding space the head is trained in)", 2)
    end
    return build(opts.classes, opts.dim, opts.embedder_sig)
end

-- Scores of the row starting at xd[off] (a float array and a whole offset — never a pointer made per row, which
-- would allocate) into h.s, then the softmax at temperature t (in place). → nothing
local function softmax_row(h, xd, off, t)
    local C, dim, w, s = #h.classes, h.dim, h.w, h.s
    local top = -math.huge
    for c = 0, C - 1 do
        local base = c * (dim + 1)
        local v = w[base]
        for j = 1, dim do v = v + w[base + j] * xd[off + j - 1] end
        v = v / t
        s[c] = v
        if v > top then top = v end
    end
    local sum = 0
    for c = 0, C - 1 do local e = math.exp(s[c] - top); s[c] = e; sum = sum + e end
    for c = 0, C - 1 do s[c] = s[c] / sum end
end

--- Train on rows of X with soft targets Y (n × classes). opts: epochs, lr (decayed by `decay` each epoch), l2, seed
--- (the order rows are visited in: the same seed, the same weights), rows (a list of row numbers to train on;
--- default all). Training continues from the head's weights. → { epochs, seconds, loss (mean cross-entropy of the
--- last epoch) }
function M.train(h, X, Y, opts)
    opts = opts or {}
    local D = M.DEFAULTS
    local C, dim = #h.classes, h.dim
    assert(X.cols == dim and Y.cols == C and X.n == Y.n, "train: X must be n × dim and Y n × classes")
    local epochs, lr, decay = opts.epochs or D.epochs, opts.lr or D.lr, opts.decay or D.decay
    local l2 = opts.l2 or D.l2
    local list = opts.rows
    local n = list and #list or X.n
    assert(n >= 1, "train: no rows")
    local order = ffi.new("int32_t[?]", n)
    for i = 0, n - 1 do order[i] = (list and list[i + 1] or (i + 1)) - 1 end
    local step = util.lehmer(opts.seed or D.seed)
    local w, s, xd, yd = h.w, h.s, X.data, Y.data
    local t0, loss = os.clock(), 0
    for _ = 1, epochs do
        for i = n - 1, 1, -1 do                                -- Fisher–Yates, seeded
            local j = step() % (i + 1)
            order[i], order[j] = order[j], order[i]
        end
        local keep = 1 - lr * l2
        loss = 0
        for k = 0, n - 1 do
            local r = order[k]
            local xo, yb = r * dim, r * C
            softmax_row(h, xd, xo, 1)
            for c = 0, C - 1 do
                local y = yd[yb + c]
                if y > 0 then loss = loss - y * math.log(s[c] + 1e-12) end
                local e = lr * (s[c] - y)
                local base = c * (dim + 1)
                w[base] = w[base] - e
                for j = 1, dim do w[base + j] = w[base + j] * keep - e * xd[xo + j - 1] end
            end
        end
        loss = loss / n
        lr = lr * decay
    end
    return { epochs = epochs, seconds = os.clock() - t0, loss = loss }
end

--- Mean cross-entropy of the head's probabilities (at temperature t) against Y's rows.
local function cross_entropy(h, X, Y, rows, t)
    local C, dim, s = #h.classes, h.dim, h.s
    local total, n = 0, rows and #rows or X.n
    for k = 1, n do
        local r = (rows and rows[k] or k) - 1
        softmax_row(h, X.data, r * dim, t)
        for c = 0, C - 1 do
            local y = Y.data[r * C + c]
            if y > 0 then total = total - y * math.log(s[c] + 1e-12) end
        end
    end
    return total / n
end
M.cross_entropy = function(h, X, Y, rows, t) return cross_entropy(h, X, Y, rows, t or h.temperature) end

--- Fit the temperature on held-out rows (the one that gives them the lowest cross-entropy, from 0.25 to 4 on a
--- geometric grid of 41 steps) and set it. → the temperature
function M.fit_temperature(h, X, Y, rows)
    local best_t, best = 1, math.huge
    for k = 0, 40 do
        local t = 0.25 * 16 ^ (k / 40)
        local ce = cross_entropy(h, X, Y, rows, t)
        if ce < best then best, best_t = ce, t end
    end
    h.temperature = best_t
    return best_t
end

--- The class probabilities of a vector (a Lua array of dim numbers), at the head's temperature → { p1, … }
function Head:probs(vec)
    assert(type(vec) == "table" and #vec == self.dim, "head: a vector of the head's dimension")
    local x = self.x
    for j = 1, self.dim do x[j - 1] = vec[j] end
    softmax_row(self, x, 0, self.temperature)
    local out = {}
    for c = 1, #self.classes do out[c] = self.s[c - 1] end
    return out
end

--- The most probable class: its name, its probability.
function Head:label(vec)
    local p = self:probs(vec)
    local best = 1
    for c = 2, #p do if p[c] > p[best] then best = c end end
    return self.classes[best], p[best]
end

--- The head as JSON text (weights at 9 significant digits: float32 precision).
function M.encode(h)
    local C, dim = #h.classes, h.dim
    local weights = {}
    for i = 0, C * (dim + 1) - 1 do weights[i + 1] = tonumber(("%.9g"):format(h.w[i])) end
    return json.encode({ format = M.FORMAT, version = M.VERSION, classes = h.classes, dim = dim,
        embedder_sig = h.embedder_sig, temperature = h.temperature, weights = weights, meta = h.meta })
end

local function finite(v) return type(v) == "number" and v == v and v > -math.huge and v < math.huge end

--- JSON text → a head for the embedding space `embedder_sig` | nil, why. Every value is checked before it is used;
--- a head trained in another space is refused.
function M.decode(text, embedder_sig)
    if type(embedder_sig) ~= "string" or embedder_sig == "" then
        return nil, "head: say which embedding space the head is for (its embedder signature)"
    end
    if type(text) ~= "string" then return nil, "head: not text" end
    local t = json.decode(text)   -- (luamemo.json never raises: nil and a reason)
    if type(t) ~= "table" then return nil, "head: not a JSON object" end
    if t.format ~= M.FORMAT then return nil, "head: not a luamemo head (format)" end
    if t.version ~= M.VERSION then return nil, ("head: version %s, this luamemo reads %d"):format(tostring(t.version), M.VERSION) end
    local cok, cwhy = check_classes(t.classes)
    if not cok then return nil, cwhy end
    if not whole(t.dim, 1, M.MAX_DIM) then return nil, "head: bad dimension" end
    if type(t.embedder_sig) ~= "string" or t.embedder_sig == "" then return nil, "head: no embedder signature" end
    if t.embedder_sig ~= embedder_sig then
        return nil, ("head: trained on vectors of %s, and the embedder here is %s — a head means nothing in another "
            .. "embedding space: retrain it"):format(t.embedder_sig, embedder_sig)
    end
    if not (finite(t.temperature) and t.temperature > 0 and t.temperature <= 100) then return nil, "head: bad temperature" end
    local C = #t.classes
    if type(t.weights) ~= "table" or #t.weights ~= C * (t.dim + 1) then
        return nil, ("head: %d classes × %d need %d weights"):format(C, t.dim + 1, C * (t.dim + 1))
    end
    local h = build(t.classes, t.dim, t.embedder_sig, t.temperature)
    for i = 1, #t.weights do
        local v = t.weights[i]
        if not finite(v) then return nil, "head: weight " .. i .. " is not a finite number" end
        h.w[i - 1] = v
    end
    h.meta = type(t.meta) == "table" and t.meta or {}
    return h
end

--- Write the head to `path`: a new file renamed into place. → true | nil, why
function M.save(h, path)
    local part = path .. ".part-" .. util.random_hex(4)
    local f, err = io.open(part, "wb")
    if not f then return nil, "head: " .. tostring(err) end
    f:write(M.encode(h), "\n")
    f:close()
    local ok, rerr = os.rename(part, path)
    if not ok then os.remove(part); return nil, "head: " .. tostring(rerr) end
    return true
end

--- Read a head for the embedding space `embedder_sig` → head | nil, why.
function M.load(path, embedder_sig)
    local size = util.file_size(path)
    if not size then return nil, "head: no file " .. tostring(path) end
    if size > M.MAX_FILE then return nil, "head: " .. path .. " is larger than a head can be" end
    return M.decode(util.read_file(path), embedder_sig)
end

return M
