-- eval/tests/test_nn_head.lua — luamemo.nn.head (plan Phase 5.5): a small classifier on frozen vectors. It learns a
-- problem it can learn; soft targets give probabilities, not just a winner; the same seed gives the same weights;
-- `rows` trains on those rows only; the temperature fitted on held-out data makes an over-confident head less so; a
-- training step allocates nothing; a saved head reads back exactly; every bad file is refused with a reason, and so is
-- a head from another embedding space (its weights mean nothing there).
--
-- Run: luajit eval/tests/run.lua --only nn_head   (only through the runner)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn head")
local check, section = T.check, T.section
local json = require("luamemo.json")
local util = require("luamemo.util")
local head = require("luamemo.nn.head")

local SIG = "static|potion-base-8M|8"
local CLASSES = { "negative", "neutral", "positive" }
local base = H.tmp_path("nn_head_" .. (os.time() % 100000))
assert(os.execute("mkdir -p " .. util.shell_quote(base)))

-- n rows of dim 8: class c's rows lean on feature c (seeded noise), a one-hot target unless `soft` says otherwise
local function dataset(n, soft)
    local step = util.lehmer(11)
    local function u() return step() / util.LEHMER_MODULUS - 0.5 end
    local X, Y, cls = head.matrix(n, 8), head.matrix(n, 3), {}
    for i = 1, n do
        local c = (i % 3) + 1
        local v = {}
        for j = 1, 8 do v[j] = u() * 0.6 end
        v[c] = v[c] + 1
        head.set_row(X, i, v)
        local y = { 0, 0, 0 }
        y[c] = 1
        head.set_row(Y, i, soft and soft(i, c) or y)
        cls[i] = c
    end
    return X, Y, cls
end
local function row(X, i) local v = {} for j = 1, X.cols do v[j] = X.data[(i - 1) * X.cols + j - 1] end return v end
local function new() return head.new({ classes = CLASSES, dim = 8, embedder_sig = SIG }) end

section("it learns", function()
    local X, Y, cls = dataset(600)
    local h = new()
    local p0 = h:probs(row(X, 1))
    check("untrained: every class equally likely", math.abs(p0[1] - 1 / 3) < 1e-12 and math.abs(p0[3] - 1 / 3) < 1e-12)
    local st = head.train(h, X, Y, { epochs = 10 })
    local right = 0
    for i = 1, X.n do if h:label(row(X, i)) == CLASSES[cls[i]] then right = right + 1 end end
    check("a separable problem: every row right", right == X.n, right)
    check("the loss is small, and training says how long it took", st.loss < 0.05 and st.seconds >= 0 and st.epochs == 10, st.loss)
    local p = h:probs(row(X, 1))
    check("probabilities sum to 1", math.abs(p[1] + p[2] + p[3] - 1) < 1e-9)
    local name, pr = h:label(row(X, 2))
    check("label: the most probable class and its probability", name == CLASSES[cls[2]] and pr == math.max(unpack(h:probs(row(X, 2)))))
end)

section("soft targets: probabilities, not just a winner", function()
    -- every row: 70 % its class, 30 % neutral — the head should say about that, not 100 %
    local X, Y, cls = dataset(900, function(_, c)
        local y = { 0, 0, 0 }; y[c] = (c == 2) and 1 or 0.7; if c ~= 2 then y[2] = 0.3 end; return y end)
    local h = new()
    head.train(h, X, Y, { epochs = 30 })
    local sum, n = 0, 0
    for i = 1, X.n do if cls[i] == 1 then sum = sum + h:probs(row(X, i))[1]; n = n + 1 end end
    check("raters split 70 / 30: the head's mean probability is near 0.7", math.abs(sum / n - 0.7) < 0.05, sum / n)
end)

section("the same seed, the same weights; rows trains those rows only", function()
    local X, Y = dataset(300)
    local a, b, c = new(), new(), new()
    head.train(a, X, Y, { epochs = 3, seed = 5 })
    head.train(b, X, Y, { epochs = 3, seed = 5 })
    head.train(c, X, Y, { epochs = 3, seed = 6 })
    check("same seed: identical heads", head.encode(a) == head.encode(b))
    check("another seed: other weights (the order matters to SGD)", head.encode(a) ~= head.encode(c))
    local only = {}
    for i = 1, X.n do if i % 3 == 2 then only[#only + 1] = i end end   -- class 3's rows only
    local h = new()
    head.train(h, X, Y, { epochs = 5, rows = only })
    check("rows: trained on one class's rows, it says that class for every row", h:label(row(X, 1)) == "positive"
        and h:label(row(X, 3)) == "positive")
end)

section("the temperature makes confidence honest", function()
    -- noisy labels: a third of the rows carry another class's target
    local X, Y = dataset(900, function(i, c) local y = { 0, 0, 0 }; y[(i % 7 == 0 or i % 5 == 0) and ((c % 3) + 1) or c] = 1; return y end)
    local h = new()
    head.train(h, X, Y, { epochs = 40, lr = 2, decay = 1 })
    local before = head.cross_entropy(h, X, Y)
    local t = head.fit_temperature(h, X, Y)
    check("over-confident on noisy data: the fitted temperature is above 1 and lowers the cross-entropy",
        t > 1 and t <= 4 and head.cross_entropy(h, X, Y) < before, t)
    check("… and it is used by probs", h.temperature == t)
end)

section("a training step allocates nothing", function()
    local X, Y = dataset(2000)
    local h = new()
    head.train(h, X, Y, { epochs = 1 })            -- (warm up: the JIT's own memory)
    collectgarbage(); collectgarbage()
    local kb = collectgarbage("count")
    collectgarbage("stop")
    head.train(h, X, Y, { epochs = 20 })           -- 40,000 steps
    local grew = collectgarbage("count") - kb
    collectgarbage("restart")
    check("40,000 steps: the Lua heap grows by less than 64 KB", grew < 64, ("%.1f KB"):format(grew))
end)

section("save and load", function()
    local X, Y = dataset(300)
    local h = new()
    head.train(h, X, Y, { epochs = 5 })
    h.temperature, h.meta = 1.37, { data = "test" }
    local path = base .. "/h.json"
    check("saved", head.save(h, path) == true and not (H.sh("ls -A " .. util.shell_quote(base))):find("part", 1, true))
    local g, why = head.load(path, SIG)
    check("read back for the same space: the same probabilities, temperature and notes", g ~= nil
        and math.abs(g:probs(row(X, 7))[2] - h:probs(row(X, 7))[2]) < 1e-6 and g.temperature == 1.37 and g.meta.data == "test", why)
    local o, owhy = head.load(path, "static|potion-base-32M|8")
    check("another embedding space: refused, saying it must be retrained", o == nil
        and tostring(owhy):find("another embedding space: retrain it", 1, true) ~= nil, owhy)
    o, owhy = head.load(path)
    check("no space named: refused", o == nil and tostring(owhy):find("which embedding space", 1, true) ~= nil, owhy)
    o, owhy = head.load(base .. "/missing.json", SIG)
    check("no file: refused", o == nil and tostring(owhy):find("no file", 1, true) ~= nil, owhy)
    local saved = head.MAX_FILE
    head.MAX_FILE = 100
    o, owhy = head.load(path, SIG)
    head.MAX_FILE = saved
    check("a file larger than a head can be: refused before it is read", o == nil
        and tostring(owhy):find("larger than", 1, true) ~= nil, owhy)
end)

section("a bad file is refused with a reason", function()
    local good = json.decode(head.encode(new()))
    local function variant(edit)
        local t = json.decode(json.encode(good))
        edit(t)
        return json.encode(t)
    end
    local cases = {
        { "not a JSON object", "{oops" }, { "not a luamemo head (format)", "[1,2]" },
        { "format", variant(function(t) t.format = "other" end) },
        { "version", variant(function(t) t.version = 2 end) },
        { "classes", variant(function(t) t.classes = { "a" } end) },
        { "distinct", variant(function(t) t.classes = { "a", "a", "b" } end) },
        { "dimension", variant(function(t) t.dim = 8.5 end) },
        { "dimension", variant(function(t) t.dim = 0 end) },
        { "need 27 weights", variant(function(t) t.weights[#t.weights] = nil end) },
        { "not a finite number", variant(function(t) t.weights[3] = "1" end) },
        { "not a JSON object", (variant(function(t) t.weights[3] = 12345 end):gsub("12345", "1e999")) },   -- (a number too large)
        { "temperature", variant(function(t) t.temperature = 0 end) },
        { "temperature", variant(function(t) t.temperature = 1000 end) },
        { "no embedder signature", variant(function(t) t.embedder_sig = nil end) },
    }
    for _, c in ipairs(cases) do
        local h, why = head.decode(c[2], SIG)
        check(("%s: refused (%s)"):format(c[1], tostring(why)), h == nil and tostring(why):find(c[1], 1, true) ~= nil, why)
    end
    -- the number checks themselves, should a decoder hand over such numbers (luamemo.json refuses them)
    for name, v in pairs({ NaN = 0 / 0, Infinity = math.huge, ["-Infinity"] = -math.huge }) do
        for field, reason in pairs({ weight = "not a finite number", temperature = "temperature" }) do
            local t = json.decode(json.encode(good))
            if field == "weight" then t.weights[3] = v else t.temperature = v end
            local h, why = H.with(json, "decode", function() return t end, head.decode, "{}", SIG)
            check(("%s as a %s: refused"):format(name, field), h == nil and tostring(why):find(reason, 1, true) ~= nil, why)
        end
    end
end)

section("new refuses what can't be a head", function()
    for _, o in ipairs({ { classes = { "a" }, dim = 4, embedder_sig = SIG }, { classes = { "a", "a" }, dim = 4, embedder_sig = SIG },
                        { classes = CLASSES, dim = 0, embedder_sig = SIG }, { classes = CLASSES, dim = 4 } }) do
        check("refused: " .. json.encode(o), not pcall(head.new, o))
    end
end)

os.execute("rm -rf " .. util.shell_quote(base))
T.finish()
