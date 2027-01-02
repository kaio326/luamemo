# luamemo eval harness

The test suite, and the benchmarks that measure how well luamemo retrieves the
right memory — none of it is shipped in the rock.

## Running the test suite

```bash
eval "$(luarocks --lua-version 5.1 path)"     # the rocks the tests load (luasocket, …)
luajit eval/tests/run.lua                     # every eval/tests/test_*.lua
luajit eval/tests/run.lua --only core,cli     # a subset (names with or without test_)
luajit eval/tests/run.lua --list              # what would run
```

Run it from the repository root. It needs LuaJIT and the native libraries
(SQLite, libsodium) — no database server. Each file runs on its own, in a clean
environment:

- its own new database — `MEMO_DB` is a fresh SQLite file in the run's
  temporary directory (tests create further databases there);
- a temporary `HOME` and XDG directories, so your `~/.memorc`, `~/.luamemorc`,
  data directory and federation keyring are never touched;
- `MEMO_PROJECT` pointing at an empty directory, so the checkout's own
  `.luamemorc` never redirects a `memo` the tests run from the repository root;
- every `MEMO_*` variable from your shell removed (the optional `MEMO_GGUF_*`,
  `MEMO_GEN_*`, `MEMO_LIB_*` and `MEMO_LIVE_*` knobs are kept) and `MEMO_EMBEDDER=hash`;
- `/dev/null` as its standard input.

A test file run on its own (`luajit eval/tests/test_x.lua`) stops at once, exit 2:
only the runner sets `LUAMEMO_TEST_RUNNER=1`, which every file checks first
(`eval/tests/_isolated.lua`). Outside the runner a file would read the
checkout's `.luamemorc`, which outranks an env `MEMO_DB`, and write to your real
database. To run one file, use `--only`.

It prints one line per file and the totals and exits 1 when anything fails; the
logs of a failing run are kept and their directory is printed. Options:
`--timeout SECONDS` (per file, default 600), `--keep` (keep the logs), `--lua
BIN` (the interpreter for the tests; default: the one running the runner).
Don't edit repository files while it runs — some tests index the live checkout.
A few tests are skipped unless their optional piece is there (e.g. the
generative sensor needs `MEMO_GEN_MODEL`). The optional ones:

| Test | Runs when | Knobs |
|---|---|---|
| `test_gguf_ffi` | the shim is built and a GGUF model is found | `MEMO_GGUF_MODEL`, `MEMO_GGUF_SHIM` |
| `test_gguf_bundle` (its last part) | a prebuilt runtime is given | `MEMO_LIVE_GGUF_BUNDLE` (built by `eval/release/gguf_bundle.sh`) |
| `test_embedders_live` | Ollama / TEI answer | `MEMO_LIVE_OLLAMA_URL` / `_MODEL` / `_DIM`, `MEMO_LIVE_TEI_URL` / `_DIM` |
| `test_rock` | `luarocks`, `git`, `jq`, `tar` are installed | — |

## Release tools (`eval/release/`)

| Script | What it does |
|---|---|
| `rockspec.lua VERSION [--check \| --print]` | Generates the rockspec (every `luamemo/**/*.lua`), or checks the committed one |
| `smoke.sh ROCKSPEC \| SRC.ROCK` | Installs the rock into a fresh tree and uses it: modules, `memo`, `memo mcp`, a tiny language model (`smoke_nn.lua`) without the C kernels and with them |
| `gguf_bundle.sh VERSION [OUT]` | Builds the prebuilt GGUF runtime for this machine |
| `nnkern_bundle.sh VERSION [OUT]` | Builds the own engine's C kernels for every kind of CPU of this platform, in one archive |
| `write_bundles.lua VERSION DIR [OUT]` | Writes the checksums of both kinds of archive into `luamemo/native/prebuilt_sums.lua` (the release workflow) |
| `eval_kit.sh VERSION [OUT]` | Packs the eval kit `memo eval install` downloads (the files `luamemo/cli/eval.lua` lists) |
| `write_evalkit.lua VERSION DIR [OUT]` | Writes the kit's checksum into `luamemo/evalkit.lua` (the release workflow) |
| `_pack.sh` | What the three scripts that pack an archive share: the platform's name, the archive and its checksum |

The workflows that use them are in `.github/workflows/`; the steps are in
[RELEASING.md](../RELEASING.md).

## Benchmarks

Retrieval only: does the memory that answers a question come back in the top k?
Generated answers are not scored, so the numbers isolate luamemo's part from the
LLM's.

| Runner | Dataset | Measures |
|---|---|---|
| `longmemeval_run.lua` | [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval) — `oracle` (default) or `_s` (`--corpus eval/data/longmemeval_s.json`) | R@k / MRR per question type |
| `locomo_run.lua` | LoCoMo (`eval/data/locomo.json`) | R@k / MRR |
| `convomem_run.lua` | ConvoMem (`eval/data/convomem.json`, built from the raw batches by `build_convomem_corpus.lua`) | R@k / MRR |
| `membench_run.lua` | MemBench (`eval/data/membench/`) | R@k / MRR per category |
| `personalization_run.lua` | the project-personalization set (`eval/personalization/`) — questions about one project's own conventions | R@k / MRR by lexical overlap |
| `recall_bench.lua` | a synthetic, paraphrased corpus (`helpers.lua` generates it) | `--mode ci` asserts the locked baseline (the suite runs it: `test_recall_bench`) |
| `rerank_bench.lua`, `projection_bench.lua` | the personalization set | the learned reranker / projection, cross-validated |
| `embedder_compare.lua`, `portability_check.lua` | — | embedders side by side; the same results across environments |
| `nn_bench.lua` | any command | a timing harness: several variants, alternating order, the median and the min–max (see below) |

### Timing: `nn_bench.lua`

A timing claim needs a quiet machine, several alternating rounds and the spread, and a benchmark that
cannot report a crash as "no output". `nn_bench.lua` runs named variants (shell commands) for at least 5
rounds, rotating which goes first, and prints the median, the min–max and the paired ratio against a
baseline. It fails the run, naming the variant, the round, the exit code and the last lines of stderr,
when a child exits non-zero (a segfault is 139), times out, prints nothing or prints no number. It refuses
to start when the load average is above 1.5 (`--force` runs anyway and labels the numbers contended), and
records the CPU, kernel, LuaJIT, compiler and git commit.

```bash
luajit eval/nn_bench.lua --rounds 7 --cpu 2 --out r.json \
  --variant 'lua=luajit bench.lua lua' --variant 'native=luajit bench.lua so' --baseline lua
# --metric last (default: the last number on the last line) | wall | a Lua pattern with one capture
# --series '^(.-)%s+([%d%.]+)%s+GMAC/s'   one command that prints several named rows
# --timeout S  seconds above 0, fractions allowed (GNU timeout, or gtimeout on macOS)
```

Exit codes: 0 done, 1 a run failed, 2 usage (bad arguments, a missing tool, an `--out` that cannot be written: found
before any round runs), 3 refused because of load. `--out` is written once, when the run succeeds, by opening the
path itself: a link (also a dangling one or a chain) or a descriptor (`/dev/fd/3`, `/proc/<pid>/fd/3`, `/dev/stdout`)
is followed by the system to what it names, and an existing file is overwritten in place, its mode kept. Before the
rounds nothing is created or changed: an existing path must be writable; a new one, or the file a dangling link names,
needs a writable directory; a link that cannot be followed (a loop, a missing directory on the way) is refused (exit 2).
The write is not atomic. The tests are `eval/tests/test_nn_bench.lua`.

`--same PATTERN` names what every round of a variant must reproduce (one capture, matched on each line of stdout:
a digest of what it computed). A round where it differs, or a run that prints none, fails the run; each variant's
value is in the result for the caller to compare.

### The engine's arithmetic: `nn/kern_check.sh`, `nn/arch_check.sh`, `nn/pool_check.sh`, `nn/quality_check.lua`

The checks for a change to `nnkern/nnkern.c`, beside the test suite
(`luajit eval/tests/run.lua --only nn_kernels,nn_codes,nn_delta,nn_llama,nn_bert,nn_gemma4,nn_fixture`). The three scripts build into a temporary
directory with `nnkern/build.sh`'s own flags and exit 1 on any difference. The library computes the same bits on every
machine with one exception (plan 7.14): on arm64 with the dot product and half-precision arithmetic it starts on a fast
path that rounds otherwise. There the checks compare both: the exact code (`nn_exact(1)`, in Lua `k.exact(true)`) bit
for bit, the fast path within limits.

| Script | What it proves | What it needs |
|---|---|---|
| `kern_check.sh` | ggml's bits: all 2^32 floats through the half conversions, quantised blocks, dots, matmuls, attention, softmax, SwiGLU, the Hadamard transform, layer norm, GELU, RoPE, SiLU, the sigmoid gate and a gated delta net's operations. Not RMS norm or the residual add: `test_nn_fixture` compares those with llama.cpp, as part of whole models. Nor the kernels over 2-, 4- and 8-bit codes (`nnkern/codes.h`), which ggml does not have: `test_nn_codes` compares them with their definition and the Lua twin | a built llama.cpp with its x86-64 AVX-512 CPU library (`LLAMA_DIR`, default `~/llama.cpp`); not in CI |
| `arch_check.sh` | the same bits from the AVX-512, AVX2 and portable builds and from four arm64 builds (the baseline, with the dot product, and the exact code of the two with a fast path); the fast path's kernels, and no others, differ, each within its tolerance | x86-64 Linux, an aarch64 cross compiler and `qemu-user` (CI job `arch-check`) |
| `pool_check.sh` | the same bits at any thread count, and a thread pool that survives forks, two callers and exit | a C compiler (the suite runs it) |
| `quality_check.lua` | on real models, the library as it ships is as good as its exact code: a text's perplexity within 1 %, the same top token at 93 % of the positions or more, embeddings at a cosine of 0.999 or more, the nearest text as near. Exit 4 past a limit; without a fast path every bit must be the same | GGUF files (CI job `speed-arm`, on `speed_models.lua`'s) |

Run `kern_check.sh` also with `--portable`, `--avx2` and `--asan`, and `pool_check.sh` with `--tsan` and `--asan`; each
script's header lists its options.

### Gemma 4's file: `nn/gemma4_convert.lua`

`luamemo.nn.gemma4` and `luamemo.nn.spbpe` read one safetensors file of luamemo's own form (described at the top of
`luamemo/nn/gemma4.lua`): the weights as Google trained them, 2, 4 or 8 bits each, laid out as the kernels read them,
with the tokenizer beside them. This makes it, 1.9 GB in half a minute, the same bytes every time:

```bash
luajit eval/nn/gemma4_convert.lua DIR OUT
# DIR: model.safetensors, config.json, tokenizer.json and generation_config.json of
#      google/gemma-4-E2B-it-qat-mobile-transformers (the revision is named in the script's header)
```

What the engine does not compute is refused by name: every setting of the language model and every tensor of the file is
either read or on the list of what is left out on purpose, each with its reason (`LEFT_OUT` and `OTHER` in
`nn/gemma4_write.lua`): the parts that see and hear, the K and V weights of the layers that use another layer's, the
scales of an 8-bit K/V cache, the model's last step 30·tanh(x / 30), which keeps the order of the scores, and the
settings of training, of the tokenizer and of how the file is stored or run. Its tests, `test_nn_gemma4`, write a small
model of Google's form, convert it and compare the engine with a plain float64 calculation of the same graph; no
download is needed.

### The engine's speed against llama.cpp: `nn/speed_bench.lua`

The G-SPEED table (plan 7.9) and the no-regression gate of every engine change. Each run is a fresh process that
loads a GGUF file, computes once untimed, then times its work: `nn/speed_run.lua` for luamemo's own engine and
`llama_ref gen-speed | embed-speed` for llama.cpp (`nn/llama_ref.c`, built by `nn/llama_ref.sh` against a llama.cpp
checkout — `eval/release/source_build.sh --llama-only DIR` builds the pinned tag). Both take the same token ids
(tokenized once by the file's own tokenizer in luamemo) and print the same lines: wall and CPU time of the timed part
(every thread), peak RSS, and an FNV-1a digest of what was computed. `nn_bench.lua` runs each group (file, kind,
thread count): at least 5 rounds, the order rotated, `--same` on the digest.

Kinds: **step** (a 15-token prompt, then 64 greedy tokens: generation tok/s, CPU ms a token, and the short prompt's
tok/s on its own row), **prompt** (904 tokens in one prompt), **embed** (a BERT file over 100 short and 25 long texts:
ms a text). `--kv f16|f32|q8_0` sets the KV cache of the step and prompt runs, for every engine. The inputs are
`eval/fixtures/speed/` (text from luamemo's own docs). With `--llama-ref` the variants are
ours, llama.cpp with flash attention off (the arithmetic the engine reproduces) and on; every table gives the medians
with min–max, ours against llama.cpp paired by round ("> 1 better", and the rounds ours was ahead), and the gate form
(each engine at its own best thread count). `--expect-same` fails the run (exit 4) where ours did not compute what
llama.cpp "off" computed — the bit-for-bit agreement holds against llama.cpp's x86-64 AVX-512 build only.

```bash
bash eval/nn/llama_ref.sh /tmp/ref                     # LLAMA_DIR, default ~/llama.cpp (built)
luajit eval/nn/speed_models.lua fetch ~/speed-models   # the pinned files: HTTPS, kept only when the SHA-256 matches
luajit eval/nn/speed_bench.lua $(luajit eval/nn/speed_models.lua flags ~/speed-models) \
  --llama-ref /tmp/ref/llama_ref --threads 1,2,4,6 --expect-same --wait-load 300 --out speed.json > speed.md

# before / after: two checkouts (each runs its own speed_run.lua), each with its own library, "pure", "exact" or
# "exact:PATH" (the library's exact code: on arm64 the one to compare with "pure" or a checkout from before plan 7.14)
luajit eval/nn/speed_bench.lua --llama q8=… --bert minilm=… --a ~/before --a-lib ~/before.so --b . --threads 1,2,4,6
```

Before/after is the gate every engine change passes (plan 7.9): the digests of A and B must be equal, and a metric of
B (speed, CPU, RSS — each by which way is better) is flagged when its median paired ratio to A's is below 0.98 with at
most 2 rounds of 5 ahead; a flagged group is measured once more, and a flag that holds is a regression (exit 4). Runs
are pinned to one CPU per core where taskset and Linux's topology allow (`--pin`, `--cpus T=LIST`); a group starts
only below `--max-load` (1.5; `--wait-load S` waits, `--force` runs and says "contended"). Exit codes: 0, 1 a run
failed, 2 usage, 3 not quiet, 4 a check failed. CI's `speed-arm` job runs it on ubuntu-24.04-arm and macos-15 (on main
and by hand). The tests are `eval/tests/test_speed_bench.lua` (the fixture models: no llama.cpp needed).

The small helpers every runner shares — the seeded random generator and shuffle, the JSON Lines reader (a corrupt
line is an error naming it), the median, text made safe for a terminal, every runner's setup from its arguments
(`runner_setup`: `--embedder`, `EMBED_PROMPTS`, `--summarizer-model`, `--weights`; a refused value exits 2) and the
embedder SPEC grammar golden_run and sentiment_head share (`parse_spec`, `spec_setup`) — are in `eval/lib.lua`, part
of the kit `memo eval` installs. Seeded results come out the same as before they were shared for all non-zero seeds
(modulo `2^31 - 1`; `eval/golden.lua` with `seed = 0` now maps to state `1` like the corpus runners, and
`test_eval_lib` checks the sequences against the old copies).

### The golden set: real searches, judged by a person

The benchmarks above are regression guards. What matters is whether the right memory comes back in
*your* use, so a small set is built from the searches an agent really made, with the right answers chosen
by the owner. Two rules keep it honest. **Pooling:** the candidates a person judges are the union of the
top results of several embedders, shuffled, with no names and no ranks, so no system's own output decides
what counts as right. **Statistics a small set can bear:** with 50 questions a difference needs a paired
bootstrap interval, not a bare number. The real text (queries, memory excerpts, labels) lives in
`~/.local/share/luamemo/eval-data/golden/` (0700, files 0600) and never in the repository.

```bash
REAL=~/.local/share/luamemo/luamemo-<hash>.db    DIR=~/.local/share/luamemo/eval-data/golden
luajit eval/golden_label.lua sample --db $REAL --scope repo:luamemo --n 50 --seed 1   # queries.jsonl
for each system:
  luajit eval/golden_run.lua rank --db $REAL --queries $DIR/queries.jsonl \
      --spec SPEC --name NAME --out $DIR/ranks_NAME.json      # SPEC: hash | gguf:PATH:DIM[:auto] | spike:…
      [--set MEMO_IMPORTANCE_CURVE=sqrt …]                    # a search setting for this run (repeatable)
luajit eval/golden_label.lua pool --db $REAL --k 10 $DIR/ranks_*.json                # pool.jsonl
luajit eval/golden_label.lua label                    # your answers, saved one by one; q to stop, rerun to resume
luajit eval/golden_run.lua report --labels $DIR/retrieval.jsonl --db $REAL --baseline hash \
      --gate G-EMB --results RESULTS_DIR $DIR/ranks_hash.json $DIR/ranks_NAME.json    # the paired report
```

`sample` records on every query the scope and database it came from; `rank` and `pool` take the scope and
database from `queries.jsonl` and refuse a mismatched `--db` or `--scope` (with `--scope` also supplying the
scope for `rank` when `queries.jsonl` records none), while `report` reads and checks `scope` from the labels
(refusing mixed-scope or mixed-db labels, with `--scope` as fallback when labels record none), so a set built
for another project cannot be ranked, pooled or reported against the wrong scope by mistake. `rank` copies
the memories into a fresh scratch database of its own (a 0700 directory under `eval-data/scratch/`, deleted
when the run ends): it never writes to the real database, whatever `MEMO_DB` says, and leaves no copy of the
memories behind. The run configures luamemo itself, so a setting reaches it only through `--set` — never the
environment or a `.luamemorc` — and only a search setting (how ranking works, never where data lives or what is
loaded), checked as `memo config set` checks it and recorded in the rankings file. The candidate numbers on the label screen (and in proposals) depend on `pool --seed`:
pooling again with another seed renumbers every query.

**Proposals.** Judging 50 pools of about 22 memories takes hours, so the answers can be prepared by someone
else, for example a model given exactly the blind screen (no system names, no ranks), then reviewed:
`golden_label.lua propose ANSWERS.jsonl` imports them (`{"qhash", "best": number or 0, "also": [numbers],
"confidence", "why"}`, numbered as in `pool.jsonl`; a malformed or repeated answer is refused and listed), and
`golden_label.lua review` shows each query with its proposal: Enter, or typing the same answer, accepts it; a
different answer overrides it. A proposal is never a label: every label records how it was made (`source`:
`owner`, `accepted` or `overridden`, with the proposal kept beside it), `status` counts each, so a result can
always be split by who decided. The screens print memory and transcript text with control characters replaced, so
an escape sequence inside a memory cannot drive your terminal.

**A second opinion.** `golden_label.lua propose --second ANSWERS.jsonl` imports a second, independent set (made on
its own blind screen) into `proposed_second.jsonl`; a set that copies most of the first word for word (more than
half of its answers to queries both sets answered, reason included) is refused: a copy is no second opinion, while independent sets share only a
few short answers. Every proposal records the pool row it was made on. `golden_label.lua agree` turns every query
where both give the same answer (the same best, the same others, or both none), on the pool row as it is now, into a
label with source `agreed`: nobody reviewed it, and both proposals are kept beside it. The queries where the two
differ, those missing a proposal in one set and those whose pool row changed since they were answered are left for
`review`; a row with nothing to choose from needs the pool built again. Review shows the second proposal too
("Second:") where both exist;
accepting and overriding still refer to the first. `status` and `golden_run.lua report` count the agreed labels
apart from the owner's. Two runs of the same model agree more often than two people would, so an agreed label is the
weakest kind there is.

A memory is identified by the sha256 of its title and body, so a memory edited or deleted since it was
labelled is counted and left out of the comparison instead of being matched by a stale id. `report` prints
R@1/3/5/10, MRR and the miss rate per system (through `eval/metrics.lua`, the definitions every runner reports),
the paired difference against the baseline with its 95 % interval (`*` when clear of zero), how many of your
best answers each system found in its top 10, and with `--gate` the lines of the gate in `plan.md` one by one (a
line this tool cannot measure says so; it is never a pass; a benchmark file that cannot be compared fails its
line). Every label is accounted for: usable, no good answer, memory changed, or not ranked by every system. A
ranking run is a system search: it writes nothing to the usage log. The tests: `test_golden_lib`,
`test_golden_run`, `test_golden_label`.

### The golden set of turns: what you say, judged by you

The same idea for the nudge of plan Phase 1 (`luamemo.sensing.trigger`): up to 200 of the owner's own typed turns, each with the assistant
turn before it, spread over strata (a rule, a correction, a command, praise, a question, a long and a short turn with
no signal) so the common "nothing to learn here" turn does not drown the rest. `eval/golden_turns.lua` reads the
Claude Code transcripts (`~/.claude/projects/*/*.jsonl`) of the projects whose folder name contains `--match`, keeps
only what the owner typed (never a tool result, a hook, a system notice, a subagent's prompt or hand-back, a task
notification or pasted content: `luamemo.sensing.typed`, the rule sensing uses),
scrubs the turn and the assistant turn before it whole with `util.redact_secrets` (before the context is cut to its
last 500 characters, so a key cut by the window cannot leave a tail), drops any turn that still looks like a
credential, and writes it under `~/.local/share/luamemo/eval-data/golden-turns/` (files 0600). Transcripts are read
one line at a time and only user and assistant records are decoded (a few hundred MB of transcripts take about
10 MB of memory).

```bash
luajit eval/golden_turns.lua sample --match luamemo --n 200 --seed 1     # turns.jsonl
luajit eval/golden_turns.lua label                      # one question per turn: should luamemo keep this?  y / n
#   answer by your own judgement; s skip, u undo, q quit; every answer is saved at once
luajit eval/golden_turns.lua propose ANSWERS.jsonl     # optional: {"id", "keep", "confidence", "why"} prepared blind
luajit eval/golden_turns.lua review                     # each turn with its proposal: Enter (or the same answer) accepts
luajit eval/golden_turns.lua propose --second ANSWERS.jsonl   # optional: a second blind set
luajit eval/golden_turns.lua agree                      # where both agree: a label with source "agreed"; the rest to review
luajit eval/golden_turns.lua report [--generative]      # today's patterns and the nudge against your labels, with Wilson intervals
```

As with searches, a proposal is never a label: each label records whether you gave it alone, accepted a proposal,
overrode one, or two proposals agreed without you, and `report` says how often your answer matched the proposal
(agreed labels left out of that count).

The labels are a test set, never training data: one honest "keep or not" per turn is what lets a score be shown
wrong. `report` prints, as the baseline, the writes sensing's rule test made until plan Phase 1.4 retired it,
judged by you (precision and recall with 95 % Wilson intervals), how many of your keep and don't-keep turns any
signal flags (the baseline a better score has to beat), each signal's share of keep turns, and that baseline's
G-CLS numbers: at least 40 judged writes, precision 0.90 or more with a Wilson lower bound of 0.75 or more. It says "not enough data" instead of a verdict when there are fewer.
Then the nudge: how often it fires on the turns you keep and on those you don't (split by who gave the label: you,
or two proposals that agreed), why, on how many prompts and at what cost in tokens, its time a turn, and the G-NUDGE
lines labels can answer: it fires on at least 70 % of the turns you keep; on at most 60 % of prompts at no more than
30 tokens a prompt; and on more of the turns you keep than today's patterns flag (their rule test is kept in
`golden_turns.lua` unchanged as that baseline). The last line, the precision of what the agent writes after a
nudge, is judged in real use (`memo usage --json` lists those writes).
`--generative` also runs the in-process model (`MEMO_GEN_MODEL`, from the environment or the settings files, as
`memo` reads them); it stops with an error when no model loads, and caches the model's answers in `gen.jsonl` per
turn, model and engine (`MEMO_GEN_BACKEND`), so a long run can stop and resume and a different model is asked again. The test:
`test_golden_turns`.

Beside R@k and MRR, every dataset runner reports what retrieval costs the agent
(`metrics.lua`, measured at the 10 results an agent gets by default):

- **miss rate**: the share of questions whose right memory is not in those 10
  (1 − R@10; a rank past 10 counts). The agent then searches again, greps or reads
  files. It is R@10 seen from the other side, reported as the event that costs.
- **bytes to hit**: the bytes the agent reads up to the right memory. These are the
  compact rows 1..rank exactly as the MCP server returns them (`luamemo.ops.compact_row`,
  bodies capped at 2000), over the questions answered within 10: mean, median, p90. A
  token estimate is bytes / 4; tokenizers differ, so the bytes are the figure.
  `bytes_on_miss_mean` is what a miss returns, wasted.

The JSON keys are `miss_rate`, `bytes_to_hit_mean|median|p90`, `est_tokens_to_hit_mean`,
`bytes_on_miss_mean` and `limit`, next to the older ones.

## `memo eval` — the benchmarks from an install

The runners are not in the rock. `memo eval` runs them from the **eval kit**: the
runners, their loaders, the personalization set, the fixtures, `baselines.json` and
`datasets.json`. It is attached to each GitHub release and checked against the
checksum the rock ships (`luamemo/evalkit.lua`).

```bash
memo eval status                      # the kit, the datasets, the embedder, what each tier needs
memo eval install                     # the release's kit (or --from a checkout of the same version)
memo eval fetch locomo convomem longmemeval_oracle    # datasets, each file checked (big ones: --yes)
memo eval run --tier standard         # quick | standard | full; --embedder mine,hash (default)
memo eval history                     # the last 3 results kept, without running
```

Each runner runs in a new scratch database, without the `MEMO_*` settings of the
shell or the project; only the GGUF runtime's and the libraries' paths are kept. The
run keeps the newest three results of each benchmark × embedder in the project's
memory, one memory each in the scope `eval:<project>` (a partial `--n` run isn't kept).
It prints them side by side with the change from each to the one before. That is the
record: no log to keep. The run also writes `report.md` (the same table) and
`summary.json`, and flags a drop against `baselines.json`: 1 point or more of R@1, or
10 % more bytes to hit, for the same benchmark, embedder and question count. Datasets go in
`~/.local/share/luamemo/eval-data` (`--data DIR` elsewhere); the
`skills/memo-run-eval` skill is the same workflow for the agent.

Every runner writes into the database `MEMO_DB` names — use a scratch one; each
run wipes its own scopes (e.g. `lme:<embedder>:<question id>`). Also set
`MEMO_NO_MAINTENANCE=1` when you run one directly (`memo eval` does it for you):
the writes would otherwise claim the digest slot and start a `memo maintain` on
the scratch database.

```bash
# hash (in-process, no GPU, a few seconds on oracle)
MEMO_NO_MAINTENANCE=1 MEMO_DB=bench luajit eval/longmemeval_run.lua --embedder hash --out /tmp/lme_hash.json

# Ollama (nomic-embed-text)
MEMO_NO_MAINTENANCE=1 MEMO_DB=bench OLLAMA_MODEL=nomic-embed-text OLLAMA_DIM=768 \
  luajit eval/longmemeval_run.lua --embedder ollama --out /tmp/lme_ollama.json

# bge-m3 on a TEI sidecar (see sidecars/)
docker compose -f eval/sidecars/docker-compose.yml up -d
MEMO_NO_MAINTENANCE=1 MEMO_DB=bench TEI_URL=http://127.0.0.1:8081/embed TEI_DIM=1024 \
  luajit eval/longmemeval_run.lua --embedder tei --corpus eval/data/longmemeval_s.json --out /tmp/lme_tei.json
```

`longmemeval_run.lua` flags: `--embedder` (`hash`, `static`, `ollama`, `tei`, `openai`,
`gguf` — one setup every runner shares, `eval/lib.lua`'s `embedder_setup`), `--weights V` (the search blend:
vector V, fts 1 − V; also in `locomo_run.lua`, `convomem_run.lua` and `personalization_run.lua`), `--corpus`, `--out`, `--n N` (the first N questions), `--k-max`
(20), `--rerank` with `--rerank-adapter` (`noop`, `ollama`, `openai`,
`cross_encoder`) and `--rerank-top-n`, `--sweep-weights 0.25,0.5,0.75` (vector
weights to compare), `--with-observations` / `--skip-temporal` /
`--no-timestamps` (ablations), `--summarizer-model`. `locomo_run.lua` and
`convomem_run.lua` take the same flags except `--sweep-weights` (LongMemEval only;
ConvoMem also lacks `--skip-observations`, which is its default);
`membench_run.lua` takes `--embedder`, `--out`, `--n`, `--k-max`, `--data-dir`,
`--cats`, `--topic`, `--scope-prefix`, `--with-observations` and `--patterns`;
`personalization_run.lua` takes `--embedder`, `--out`, `--corpus`, `--queries` and
the `--rerank*` flags.

Environment the runners read: `MEMO_STATIC_MODEL` (static: a listed model, installed, or a
Model2Vec folder's path luamemo can read — EMBEDDERS.md says which; required: the static embedder has no default,
`memo calibrate` picks potion-base-8M-f16 or -q8; its own dimension), `OLLAMA_URL` / `OLLAMA_MODEL` / `OLLAMA_DIM`,
`TEI_URL` / `TEI_MODEL` / `TEI_DIM`, `OPENAI_URL` / `OPENAI_MODEL` /
`OPENAI_DIM` / `OPENAI_API_KEY`, `MEMO_GGUF_MODEL` / `MEMO_GGUF_DIM`,
`RERANK_URL` / `RERANK_MODEL` / `RERANK_API_KEY` (cross-encoder),
`EMBED_MAX_CHARS` (the longest text sent; default 0 = no cap — `memo eval` uses 8000
for ollama and 24000 for TEI), `EMBED_TIMEOUT_MS`, `INGEST_BATCH_SIZE`
(rows per `write_many` batch, 50), `INGEST_MODE=perrow` (one write per row).

Datasets live in the gitignored `eval/data/`; each runner's header says where to
download its data. Small fixtures for the smoke tests are tracked in
`eval/fixtures/`.

## Results

The current numbers come from luamemo 0.5.2 (2026-10-22), measured with `memo eval
run`. Every figure, with p90 and the bytes a miss returns, is in
[baselines.json](baselines.json), which `memo eval` compares runs against.

The machine was Linux x86_64 (WSL2): EmbeddingGemma on the CPU, nomic-embed-text and
bge-m3 on an RTX 2060. `EMBED_MAX_CHARS` was 8000 for nomic-embed-text and 24000 for
bge-m3 (`memo eval`'s defaults); hash and EmbeddingGemma ran uncapped (EmbeddingGemma
truncates at its 2048-token context).

| Benchmark | Embedder | R@1 | R@5 | R@10 | MRR | Miss rate | Bytes to hit mean / median / p90 | ≈ Tokens |
|---|---|---|---|---|---|---|---|---|
| Project personalization (36) | hash | 58.3 | 88.9 | 94.4 | 0.702 | 5.6 % | 1,117 / 564 / 2,495 | 279 |
| | static (potion-base-8M)³ | 61.1 | 80.6 | 94.4 | 0.716 | 5.6 % | 1,135 / 541 / 3,540 | 284 |
| | EmbeddingGemma (GGUF) | 94.4 | 100 | 100 | 0.964 | 0 % | 583 / 512 / 573 | 146 |
| | nomic-embed-text | 80.6 | 100 | 100 | 0.881 | 0 % | 711 / 514 / 1,090 | 178 |
| | bge-m3 (TEI) | 94.4 | 100 | 100 | 0.965 | 0 % | 568 / 511 / 572 | 142 |
| LongMemEval oracle (500) | hash | 100 | 100 | 100 | 1.000 | 0 % | 2,235 / 2,240 / 2,256 | 559 |
| | static (potion-base-8M)³ | 100 | 100 | 100 | 1.000 | 0 % | 2,237 / 2,242 / 2,260 | 559 |
| | EmbeddingGemma (GGUF) | 100 | 100 | 100 | 1.000 | 0 % | 2,234 / 2,239 / 2,256 | 558 |
| | nomic-embed-text | 100 | 100 | 100 | 1.000 | 0 % | 2,236 / 2,241 / 2,259 | 559 |
| | bge-m3 (TEI) | 100 | 100 | 100 | 1.000 | 0 % | 2,233 / 2,238 / 2,255 | 558 |
| LoCoMo (1,986)² | hash | 45.7 | 69.0 | 82.6 | 0.569 | 17.4 % | 5,940 / 2,222 / 15,518 | 1,485 |
| | static (potion-base-8M)³ | 49.1 | 73.7 | 84.5 | 0.606 | 15.5 % | 5,267 / 2,223 / 13,324 | 1,317 |
| | EmbeddingGemma (GGUF) | 59.0 | 84.6 | 93.1 | 0.702 | 6.9 % | 4,676 / 2,220 / 11,092 | 1,169 |
| | nomic-embed-text | 53.2 | 79.3 | 88.4 | 0.649 | 11.6 % | 4,910 / 2,223 / 12,383 | 1,228 |
| | bge-m3 (TEI) | 58.5 | 84.6 | 92.3 | 0.699 | 7.7 % | 4,619 / 2,219 / 11,077 | 1,155 |
| ConvoMem (2,478)¹ | hash | 82.9 | 96.5 | 96.5 | 0.892 | 3.5 % | 2,489 / 2,211 / 4,420 | 622 |
| | static (potion-base-8M)³ | 82.4 | 96.5 | 96.5 | 0.888 | 3.5 % | 2,499 / 2,214 / 4,426 | 625 |
| | EmbeddingGemma (GGUF) | 91.8 | 96.5 | 96.5 | 0.940 | 3.5 % | 2,228 / 2,211 / 2,217 | 557 |
| | nomic-embed-text | 90.9 | 96.5 | 96.5 | 0.935 | 3.5 % | 2,261 / 2,213 / 2,219 | 565 |
| | bge-m3 (TEI) | 92.5 | 96.5 | 96.5 | 0.944 | 3.5 % | 2,213 / 2,210 / 2,215 | 553 |
| MemBench (8,500)² | hash | 42.8 | 73.0 | 83.8 | 0.560 | 16.2 % | 895 / 509 / 2,198 | 224 |
| | static (potion-base-8M)³ | 51.7 | 81.2 | 89.7 | 0.645 | 10.3 % | 772 / 419 / 1,803 | 193 |
| LongMemEval `_s` (500)⁴ | hash | 55.2 | 73.8 | 83.2 | 0.638 | 16.8 % | 4,959 / 2,237 / 13,350 | 1,240 |
| | static (potion-base-8M) | 71.8 | 90.8 | 94.8 | 0.806 | 5.2 % | 3,576 / 2,237 / 6,686 | 894 |

¹ ConvoMem was re-measured on 2026-11-22 with the unreleased code after 0.5.4, in which a question about
a period that is still running ranks the newest memories first (CHANGELOG `[Unreleased]`). Its sessions carry no dates, so the order they
were written in breaks some ties: R@1 moved by 0.1–0.2 points, R@5, R@10 and the miss rate not at all.
The GPU table further down is older and was not re-measured.
² Re-measured with hash on 2026-12-05, when hash's search blend became 0.5 / 0.5 (plan Phase 5.6, "The search blend"
below): LoCoMo R@1 +0.4, LongMemEval `_s` R@1 +1.0, MemBench R@1 +0.1; ConvoMem, personalization and LongMemEval oracle
rank every question as before.
³ The static embedder (plan Phase 5.4), measured 2026-12-05 with `memo eval run --embedder static:<the model's
folder>` (its own blend, 0.7 / 0.3). On the code map: R@1 42.5 %, miss 17.5 % (hash 37.5 % and 27.5 % on today's tree).
⁴ Re-measured on 2026-12-29. The runner stored each session's id as its title, and in this set the ids of the right
sessions, and only theirs, begin with `answer_`; now every title is "Session". Before: hash 55.2 / 73.6 / 83.4, static
72.6 / 91.0 / 94.4. Every other LongMemEval number in these documents was measured with the old titles.

### Other things the agent pays for (0.5.2, 2026-10-23)

**Session's fixed cost** — what luamemo sends before the first search (`memo eval run session`; re-measured 2026-11-05):

| Usage rules | Tool definitions (all 27 / `MEMO_MCP_TOOLS=core` 16) | Brief | Total | ≈ Tokens |
|---|---|---|---|---|
| 1,944 | 16,019 / 11,072 | 338 | 18,301 / 13,354 bytes | 4,575 / 3,339 |

**Code map** — 40 "where is X done?" questions over luamemo's own modules, `index_search` against grep
(grep: files ranked by how many of the question's words they hold, read whole):

| | R@1 | R@5 | R@10 | Miss rate | Bytes to hit (mean / median) |
|---|---|---|---|---|---|
| hash | 40.0 | 70.0 | 72.5 | 27.5 % | 294 / 172 |
| EmbeddingGemma-300M | 52.5 | 82.5 | 92.5 | 7.5 % | 291 / 172 |
| EmbeddingGemma-300M, task prompts | 62.5 | 77.5 | 92.5 | 7.5 % | 307 / 161 |
| grep | — | — | — | 5.0 % | 86,125 / 60,005 |

The code map reaches the right file in about 290 bytes where grep reads about 86 KB (300×).
grep misses less often (5 %): it finds a file by its words, but it hands over the whole file.

**Speed and footprint** (`memo eval run perf`, this machine: 12 CPU cores, RTX 2060, WSL2):

| Search p50 / p95 ms at 1k · 20k · 100k memories (768-d) | Query embed: hash / gguf | Writes/s: hash / gguf | Server: start / first search | Server RSS: idle / after a search / with the GGUF model | Database |
|---|---|---|---|---|---|
| 5.1/6.3 · 75/100 · 297/383 | 0.05 ms / 39 ms | 1,687 / 2.9 | 247 / 277 ms | 4 / 10 / 375 MB | 4.3 MB per 1k |

Every search scores every vector in scope, so its time is linear in the memories.

**Task prompts and a second EmbeddingGemma**, on the GPU (vectors differ from the CPU's by cosine
0.9995, so these are `@gpu` rows of their own; a local CUDA build of llama.cpp b11829 made them,
which the release's prebuilt runtime, CPU only, does not). R@1 / R@5 / R@10 and miss rate:

| Benchmark | 300M | 300M + prompts | EmbeddingGemma 2 | EG2 + prompts |
|---|---|---|---|---|
| Personalization | 94.4 / 100 / 100 · 0 % | 94.4 / 97.2 / 100 · 0 % | 91.7 / 100 / 100 · 0 % | 94.4 / 100 / 100 · 0 % |
| Code map | 52.5 / 85 / 92.5 · 7.5 % | 62.5 / 77.5 / 92.5 · 7.5 % | 47.5 / 75 / 85 · 15 % | 55 / 85 / 87.5 · 12.5 % |
| LoCoMo | 59.0 / 84.7 / 93.1 · 6.9 % | 57.9 / 84.6 / 93.0 · 7.0 % | 48.6 / 71.7 / 82.7 · 17.3 % | 61.2 / 85.2 / 93.4 · 6.6 % |
| ConvoMem | 92.0 / 96.5 / 96.5 · 3.5 % | 92.5 / 96.5 / 96.5 · 3.5 % | 90.8 / 96.5 / 96.5 · 3.5 % | 93.6 / 96.5 / 96.5 · 3.5 % |
| LongMemEval oracle | 100 | 100 | 100 | 100 |

- **Prompts help little on the 300M model** (code map +10 R@1, the rest within ±1) and **a lot on
  EmbeddingGemma 2**: its LoCoMo R@1 goes from 48.6 to 61.2 and its miss rate from 17.3 % to 6.6 %.
- **EmbeddingGemma 2 needs its prompts.** With them it is the best on LoCoMo (61.2 / 85.2 / 93.4)
  and ConvoMem (93.6), at 2.5× the CPU cost of the 300M model; without them it is worse than the old one.
- The setting's own default stays `MEMO_EMBED_PROMPTS=none`, and the baselines above are without prompts;
  `memo calibrate` writes `auto` for a project with EmbeddingGemma 2.

**An LLM reranker** (`gemma4:e4b` through Ollama, top 20, thinking off) on EmbeddingGemma-300M,
GPU, against the same without it:

| Benchmark | Without | With gemma4 | Rerank per search |
|---|---|---|---|
| Personalization (36) | R@1 94.4 · 583 bytes | R@1 77.8 · 714 bytes | 7.5 s · 1,929 tokens |
| LoCoMo (1,986) | R@1 59.0 · miss 6.9 % · 4,676 bytes | R@1 42.1 · miss 9.2 % · 5,939 bytes | 5.8 s · 3,092 tokens |

It lowers R@1 by 17 points (personalization) and 17 (LoCoMo), raises the miss rate, and costs seconds and
thousands of model tokens on every search. A 7.5B model asked to score twenty candidates ranks them worse
than the embedder alone did; the May 2026 result for a 1B model (−20 points) holds at 7.5B.
The learned reranker (cross-validated on the personalization set) is also not an improvement over
EmbeddingGemma: R@1 94.4 → 91.7 (hash: 58.3 → 44.4); the learned projection leaves it unchanged (91.7 → 91.7).

MemBench and LongMemEval `_s` with the other embedders aren't measured on this
store yet. A miss returns ~22 KB on LoCoMo and `_s` (10 whole sessions), ~4.6 KB on
ConvoMem and ~3.4 KB on MemBench. Run times on that machine, standard tier:

| Embedder | personalization | LoCoMo | ConvoMem | LME oracle |
|---|---|---|---|---|
| hash | < 1 s | 3 s | 14 s | 10 s |
| EmbeddingGemma (CPU) | 6 s | 7 min | 1 h 56 min | 1 h 1 min |
| nomic-embed-text (GPU) | 43 s | 1.5 min | 4.5 min | 1 min |
| bge-m3 (GPU) | 2 s | 1 min | 9 min | 14 min |

MemBench with hash took 21 minutes, and LongMemEval `_s` 5 minutes.

LongMemEval `_s` with all three embedders, measured on the previous (Postgres)
store:

| Embedder | n | R@1 | R@5 | R@10 | R@20 | MRR |
|---|---|---|---|---|---|---|
| hash | 500 | 49.0 % | 69.4 % | 81.0 % | 91.2 % | 0.586 |
| nomic-embed-text 768d (Ollama) | 500 | 64.8 % | 81.8 % | 90.0 % | 94.4 % | 0.733 |
| **bge-m3 1024d (TEI)** | **500** | **87.0 %** | **96.4 %** | **98.6 %** | **99.6 %** | **0.913** |

- **The embedder is the dominant lever.** `nomic-embed-text` → `bge-m3` adds
  about 15 points of R@5 with no other change.
- **A cross-encoder is a clear gain on long memories** when it reads them whole:
  `bge-reranker-v2-m3` takes LoCoMo's R@1 from 60.0 % to 77.7 % on `bge-m3` (493 questions,
  [RETRIEVAL_TUNING.md](../RETRIEVAL_TUNING.md)). The "adds nothing" that stood here came
  from runs in which every rerank had failed.
- **`noop` reranking hurts a strong embedder** (R@1 −7.5 points on bge-m3) while
  it lifts a weaker one (+12 points R@1 on nomic).

Moving to the SQLite store (0.5.0) changed the published numbers by less than 0.3
points, with three exceptions: ConvoMem's R@1 rose by up to 0.8 points (since 0.5.2 a
tie in the search's rank fusion is ordered the same way on every run; before, it
depended on the process); nomic-embed-text moved on personalization (R@1 80.6 %, was
72.2 %) and LoCoMo (R@5 79.3 %, was 77.3 %; R@10 88.4 %, was 87.7 %); and hash moved on
LongMemEval `_s` (R@1 54.2 %, was 49.0 %). bge-m3 on `_s` has not been measured on the
SQLite store yet.

Phase-by-phase analyses and every reproduce command:
[results/longmemeval.md](results/longmemeval.md), [results/locomo.md](results/locomo.md),
[results/convomem.md](results/convomem.md), [results/recall_bench.md](results/recall_bench.md).
The published numbers are in `baselines.json` and the `.md` files in `results/`
(older runs on the previous store are labelled as such); the raw JSON of each run
stays on the machine that ran it (gitignored).

## The 100,000-entry corpus

The public benchmarks have one question per conversation and no history of use. To measure what only
a long-lived store has — scale, the learned reranker, maintenance — `memo eval build-corpus` makes a
database of luamemo's own rows, kept apart from every project (`$XDG_DATA_HOME/luamemo/eval-data/bench-100k.db`;
named `bench*.db`, labelled `lm_meta bench = 1`; the builder and the runners refuse any other file).

| Part | Where the rows come from |
|---|---|
| Code (`codeindex:<project>`) | `memo index ingest`'s own code over real trees: the owner's repositories, the Python / Ruby / Perl standard libraries as huge single scopes (sampled with a seeded order), Node packages, Lua rocks |
| Documents, ADRs, `ARCH:` / `DECISION:` comments, git history (`repo:<project>`) | `memo calibrate`'s scan (`luamemo.cli.calibrate.scan`) over the same projects and the READMEs under `/usr/share/doc` |
| Agent-written decisions, plans, facts | the owner's own notes (planner, change-log, research, per-project memory notes), split into sections as calibrate splits a README |
| Vectors | the configuration in use (EmbeddingGemma 2, task prompts, 24,000 characters), in the real `embedding` column |

Nothing is invented from random words; the mix follows what two real databases hold (98 % code rows).
The stages: `build` (resumable; hours), `rescan`, `queries` (labelled questions with a measured overlap),
`paraphrase` (a model rewrites a sample in other words; cached in `<db>.paraphrases.jsonl`), `simulate` (a
history written by the real code from a click model with recorded parameters). The benchmarks, in the
`corpus` tier: `scale` and `learned`. Raw chat transcripts and personal notes are not read.

The questions that busy projects are asked more than once: `simulate` asks every history question of a scope
with 200 or more of them (`--heavy-min`) six times (`--heavy-cycles`), a week apart, so the largest scopes
reach 1,000 and ~10,000 logged searches. Only four scopes are that large; the rest stay at one pass.

**Measurement** (2026-10-25, under the shipped defaults — importance curve `sqrt`, "the same memory" at 0.95 —
EmbeddingGemma 2 with task prompts, 114,927 rows, 898 sources, 13,104 labelled questions, 22,499 simulated
searches with 8,260 corrections / confirmations / misses):

| Benchmark | Eval questions | R@1 | R@5 | R@10 | MRR | Miss rate | Bytes to hit (mean / median) | Search ms (p50 / p95) |
|---|---|---|---|---|---|---|---|---|
| scale | 4,920 | 65.6 | 82.0 | 85.9 | 0.724 | 14.1 % | 624 / 148 | 49 / 118 |

By kind of question (R@1 / R@10): a symbol from its docstring 81.1 / 94.6 (88.8 / 99.6 when the question quotes
the docstring); a README section 71.7 / 96.3; a file from two names it defines 70.1 / 92.9; who requires a
module 31.9 / 73.4 (up to eight right answers); a note's content 46.4 / 54.4 and its heading 11.0 / 43.8 (the
planner repeats headings); a commit 1.1 / 18.9; **questions a model wrote in other words, sharing almost
none of their answer's words: 18.2 / 50.7** — the average above blends them with the easy ones. The commit
rows used to lose outright to the "Agent instructions" rows (importance 5 against 2): a result's score is the
similarity times the row's importance weight, and under `linear` that spread (30x) was wider than the
similarity ever covers; `sqrt` (5.5x) narrows it (the section on the curve below). Two things made an earlier
version of this table (R@1 52.3) worse than the store deserved, both of the benchmark's making and both fixed:
a file question's answer was only the file's own row (the symbols it defines, which name the file, count now),
and a rescan had written the README rows twice, so half of those questions had an identical twin ranked first.

**Rerun 2026-11-09 under 0.5.3's gate** (same database and defaults; `sqrt`, 68.0 without reranking, 1,822
questions in scopes with a history — down from 2,607 because the probes gate now skips a scope with too
few memories to check for harm, below):

| Learned reranker, R@1 without it | after 100 outcomes | after 1,000 | after 10,000 |
|---|---|---|---|
| ΔR@1 (95 % CI) | +4.56 (±1.03) | +4.67 (±1.05) | +4.67 (±1.05) |
| … on the 1,656 questions whose answer nobody had confirmed before | +4.89 | +4.95 | +4.95 |
| scopes promoted / rejected (by the probes gate) / skipped | 10 / 0 (0) / 374 | 10 / 0 (0) / 374 | 10 / 0 (0) / 374 |

Fewer scopes promote than before (10 against 76), because most now fail the probes gate's own minimum (5
memories with a title nobody has confirmed, to check the model for harm) rather than the old loss-only gate.
The unconfirmed-questions row is new: those are exactly the queries round 1's review found invisible to the
old gate (every training example was a case where a reinforced memory should win), and the lift holds on them
too. This run used only `sqrt`; the `linear` row below is **from before the fix** and is kept for history, not
as a current number — the gate it was measured under leaked the confirmation count into its own test.

| Learned reranker, R@1 without it (pre-0.5.3, superseded above) | after 100 outcomes | after 1,000 | after 10,000 |
|---|---|---|---|
| under `sqrt`, 63.9 without: ΔR@1 (95 % CI), 2,607 questions | +3.38 (±1.12) | +3.38 (±1.17) | +1.99 (±1.07) |
| under `linear`, 61.7 without | +0.38 (±0.93) | +5.56 (±1.30) | +6.44 (±1.36) |
| scopes promoted / rejected / skipped | 76 / 0 / 308 | 76 / 0 / 308 | 76 / 0 / 308 |

Read every number here with the caveats: the person is simulated (a click model the learner may fit — a real
person's corrections are noisier), the gain is pooled over the scopes the gate promoted, and a point trains on
the newest N outcomes *of each scope*, so a scope with fewer outcomes than N contributes all it has: the step
from 1,000 to 10,000 comes from the handful of scopes that have more than 1,000 (the largest has 9,654),
repeated six times each (`--heavy-cycles`).

**The other four suites** (same database and day):

| `task_cost` — bytes read before the file that answers (214 small projects) | n | code map R@1 / R@10 | code map bytes to hit | grep bytes to hit / miss |
|---|---|---|---|---|
| all | 300 | 74.3 / 90.3 | 177 | 75,772 / 12.3 % |
| questions written in other words by a model | 52 | 23.1 / 55.8 | 324 | 133,774 / 48.1 % |
| verbatim fragments (what grep is made for) | 248 | 83.5 / 97.6 | 165 | 69,137 / 4.8 % |

| `multiscope` — 800 questions | 1 scope | 2 | 4 | 8 |
|---|---|---|---|---|
| R@1 | 65.9 | 62.1 | 62.0 | 62.4 |
| R@10 | 86.4 | 79.4 | 80.6 | 80.2 |
| search ms, p50 (p95 at 8) | 48 | | | 65 (134) |

The right scope plus its project's other scope (`repo:` + `codeindex:`, 203 questions): R@1 49.8 against 50.2
for the right scope alone, R@10 77.8 against 78.3. The extra scopes are other projects of the same kind
(another project's code for a code question). Widening costs rank because a result's score is the similarity
times the row's importance weight, and a bigger pool holds more heavy rows with weak matches; under `sqrt` the
cost is 3½ points over eight scopes (under `linear` it was 15½). A row of another scope that says exactly what
the gold row says counts as a hit.

| `maintenance` (a copy) | rows | consolidate ms over 500 · 1000 · 2000 · 5000 | redundant rows over 1000 / 5000 | R@10 before → after collapsing the groups, at 0.85 (at 0.95) |
|---|---|---|---|---|
| the largest scope (`codeindex:cpython-stdlib`, re-scoped as memory in the copy) | 23,094 | 194 · 567 · 2,282 · 15,225 | 277 / 1,193 | 99.7 → 90.3 (99.0) |
| largest `repo:` scope (`repo:luamemo`) | 450 | 148 · 122 · 118 | 288 | 78.0 → 26.3 (78.0) |

The code index is out of consolidation's reach by design, so the benchmark treats the Python standard library's
rows as a 23,000-memory scope in its copy of the database to measure what the near-duplicate search costs at
that size. Consolidation looks only at the `max_rows` most important rows (at most 5,000; the pairwise search is
O(n²)). The old default similarity threshold, 0.85, did not mean "near-duplicate" with EmbeddingGemma 2 and
task prompts: single-link grouping chained the scope's rows into one group (251 of the 450 in `repo:luamemo`,
918 of the first 1,000 in the Python standard library); at 0.95 the largest group has 3 rows and 3 rows are
flagged there (28 in the standard library, where the same docstring really does repeat). The default is 0.95
now, with a limit on how large a group may be before it is only reported. "Collapsing" here keeps the first row
of each group and writes no summary — the worst case; a merge with a summarizer keeps what the rows said, and
the original is archived and reviewed before it is deleted.

### How importance weighs in ranking (`MEMO_IMPORTANCE_CURVE`)

**Since November 2026 the default is `bonus`:** relevance ranks, importance multiplies a score by at most
1 + `MEMO_IMPORTANCE_BONUS` (0.10), and a relevant core memory (e.g. an org directive) comes first
(RETRIEVAL_TUNING.md, *How a search ranks*). It was measured against the old curves on real searches (plan Phase 15), the gate written before the
numbers: the golden set of 50 searches of this repository (`golden_run.lua`, 46 usable; MRR, 95 % paired
intervals), the corpus below (R@1), and LoCoMo, ConvoMem and LongMemEval with hash (every question compared):

| | `sqrt` (the old default) | no importance at all | `bonus`, β 0.10 |
|---|---|---|---|
| golden set, EmbeddingGemma 2 | 0.612 | 0.790 | 0.802 (+0.191 [+0.094, +0.295]) |
| golden set, hash | 0.718 | 0.722 | 0.741 |
| corpus scale (commits · who-requires · note headings) | 65.6 (1.1 · 31.9 · 11.0) | 73.6 (56.8 · 78.1 · 34.1) | 74.1 (56.8 · 77.4 · 33.8) |
| corpus, 8 scopes · code map task | 62.4 · 74.3 | 72.0 · 77.7 | 72.4 · 79.3 |
| public benchmarks | — | every question ranked the same | every question ranked the same |

`sqrt` multiplied by the importance itself: a dense embedder's similarities lie close together, so the scope's
most important memories came first for unrelated questions. `bonus` is a factor and not an amount added,
because a question that names a time fuses the result lists by rank (scores near 0.02) and any added amount would
outweigh them. β was chosen on the corpus (0.05, 0.10 and 0.20 tried), then checked on the golden set. To
compare a curve on the golden set, pass it to the ranking run — `golden_run.lua rank … --set
MEMO_IMPORTANCE_CURVE=sqrt` (a ranking run never reads the environment); `corpus_run.lua` reads
`MEMO_IMPORTANCE_CURVE` from the environment. The measurement that first chose `sqrt`, kept for its history:

The same benchmarks under each curve (`MEMO_IMPORTANCE_CURVE=sqrt luajit eval/corpus_run.lua --suite scale …`),
same database, same questions. `linear` is the importance itself: 0.2 to 6 is a 30x spread; `sqrt`, the default
from this measurement until November 2026, is 5.5x, and `log` (log2(1+x)) 11x:

| | linear | sqrt | log |
|---|---|---|---|
| scale, R@1 / R@10 / miss rate | 63.9 / 85.0 / 15.0 % | 65.6 / 85.9 / 14.1 % | 65.2 / 85.7 / 14.3 % |
| a note's content, R@1 / R@10 | 22.4 / 47.7 | 46.4 / 54.4 | 43.9 / 54.4 |
| a README section's sentence, R@1 / R@10 | 42.6 / 86.9 | 89.3 / 100 | 84.4 / 100 |
| a commit, R@1 / R@10 | 0.0 / 7.4 | 1.1 / 18.9 | 1.1 / 16.8 |
| a symbol from its docstring, R@1 | 80.9 | 81.1 | 80.9 |
| multi-scope, R@1 over 1 · 2 · 4 · 8 scopes | 59.6 · 48.2 · 45.1 · 44.1 | 65.9 · 62.1 · 62.0 · 62.4 | 63.4 · 58.1 · 56.9 · 56.5 |
| code map against grep (task cost), R@1 | 73.0 | 74.3 | 73.0 |

Where the gain is, it is large (a note or a sentence that the match finds but a more important memory used to
cover); where there was nothing to gain, nothing moved, and no kind of question got worse. What this does not
say: the questions are generated, the importances are the ones calibrate and the code index assign, and a
person's memories mix them differently. On two real databases (copies of the owner's) 14 realistic questions
changed their first result in 1 case, and in 6 of 7 questions of the larger project the lower ranks lost rows
that did not belong (an importance-9 session summary appearing fourth for a question about a server login).
It is a reason to check `sqrt` on a real usage log (`memo usage`), not a measurement of real use.

### Which model should summarize (`eval/summarizer_bench.lua`)

Twelve batches of six consecutive sections of real notes, through each of these two backends with the identical prompt
and parser:

| | in-process gemma-4-E4B-it Q4_0 (CPU) | Ollama gemma4:e4b Q4_K_M (RTX 2060) |
|---|---|---|
| seconds per batch (mean · median · range) | 78.0 · 78.5 · 36–139 (+28 s load once) | 16.6 · 13.2 · 10–35 |
| answer parsed | 0 % as it comes (it wraps the JSON), 100 % taking the first `{…}` | 92 % (one "prediction aborted") |
| concrete tokens kept (numbers, identifiers, file names) | 16.5 % | 24.0 % |
| tokens in the summary found in no source | 3.9 % | 9.4 % |
| summary length / source length | 17 % | 28 % |

Neither wins on quality (Ollama keeps more and invents more). Either keeps a quarter or less of the concrete tokens of what
it folds, which is why a folded memory is archived and reviewed before it is deleted, not deleted at once.

No metric here sees a reversed meaning: `--read NAME` writes every batch's sources beside each summary, with a `Marks:`
line, to `$XDG_DATA_HOME/luamemo/eval-data/summaries/NAME.md` (0600; the notes are the owner's) for a person to mark what
is reversed or false. Read that way (plan Phase 3.3, 2026-11-27), gemma-4 E4B flipped a statement in 2 of 12 batches
("the sigmoid never hits 1.0" became "caps at 1.0") while keeping every concrete token. The bench also prints the
concrete tokens kept **per 100 characters** of summary: plain "keeps" rewards a longer summary. A model is prompted in
its own chat format, read from its template, and the report names it.

For choosing a default model (plan Phase 4), three flags change the in-process model's request and need
`--backend gguf`: `--threads N` sets its CPU threads (background maintenance runs with 2); `--prompt plain` asks for
plain text instead of JSON and takes the answer's first line as the title; `--full` times a full batch exactly as
scheduled maintenance builds one (20 memories clipped to a 4096 context, 600 answer tokens:
`summarizers/gguf.request`). The report adds the run's peak memory (weights and the rest, Linux). With one backend,
`--read NAME` also writes `NAME.json` (its summaries and each whole answer), and `--blind OUT NAME NAME…` puts those
runs' summaries of the same batches into `OUT.md` in a shuffled order under letters, naming no model, with the
letters' key in `OUT.key.json`: a reader who knows which model wrote a summary cannot mark it blind.

What that found (2026-11-30, the same 12 batches, 4 threads, Q4_K_M; reversals marked blind, each checked against the
notes and the code, then unblinded). The JSON prompt unless a row says plain text. For a JSON row, "parsed" counts
what the summarizer would store, the first `{…}` of the answer (bare JSON, the whole answer: Qwen3.5 11 of 12,
LFM2.5 3 of 12, gemma-4 none — it wraps it); for a plain-text row, an answer whose first line, with a heading mark,
bold or a "Title:" label dropped, still has words — that line is the title, the rest the body, and a one-line answer
is both — which the summarizer, asking for JSON, would not store:

| model | parsed | keeps | invented | s/batch | peak memory | summaries with a reversal |
|---|---|---|---|---|---|---|
| gemma-4 E4B Q4_0 (the ceiling) | 12/12 | 15.7 % | 5.7 % | 97.5 | 7.2 GB | 1 |
| Qwen3.5-0.8B | 11/12 | 17.6 % | 4.6 % | 22.8 | 932 MB | 3 |
| SmolLM2-360M, plain text | 12/12 | 28.0 % | 0.5 % | 29.9 | 661 MB | 1 (most answers copy a note) |
| Granite 4.0 350M, plain text | 12/12 | 13.9 % | 1.7 % | 11.0 | 636 MB | 2 (a third copy a note) |
| LFM2.5-1.2B | 12/12 | 6.9 % | 1.7 % | 16.0 | 1.4 GB | — (over 1 GB) |
| Gemma 3 1B | 5/12 | 21.0 % | 7.0 % | 43.9 | 1.2 GB | — |
| Gemma 3 270M | 2/12 | 0 % | — | 6.4 | 0.4 GB | — |

SmolLM2 and Granite write no usable JSON; in plain text they often repeat a note word for word, which "keeps" and
"invented" cannot see (an echo keeps facts and invents none). None was good enough to summarize by default, so luamemo
has no default language model: without `MEMO_GEN_MODEL` folded memories are joined as they were. Greedy text repeats
exactly at a fixed thread count, but can differ between 2 and 4 threads.

**gemma-4-E2B on luamemo's own engine (plan Phase 8.7, 2026-12-30).** `--gguf-model` takes what `MEMO_GEN_MODEL` takes,
so also a listed model's name or the path of a folder that holds one (and `MEMO_GEN_BACKEND` says what runs a
`.gguf`). "Invented" used to count another spelling of a source's token ("2026" of 2026-11-02, "v0.3.0" for
0.3.0); that is now reported apart, as "respelled", and `--score NAME…` measures saved runs again, which is how both
rows here were counted (the table above keeps the old count, its 5.7 % is the 3.7 % and 2.0 % here). The same 12
batches of six notes, each model asked the way luamemo's summarizer asks it, so the rows compare the two as luamemo uses
them, not the models alone: E2B's prompt also asks for a note under 1,500 characters, which decides much of "keeps" and
"s/batch" (in the trial before this engine was built E2B kept 28.6 % without that line and 16.1 % with it), and its
answer is read by `luamemo.fields`, not by the parser above:

| model | parsed | keeps | invented | respelled | s/batch | peak memory | reversed · false · slip · fine |
|---|---|---|---|---|---|---|---|
| gemma-4 E4B Q4_0, llama.cpp, 4 threads | 12/12 | 15.7 % | 3.7 % | 2.0 % | 97.5 | 7.2 GB | 2 · 1 · 1 · 8 |
| gemma-4-E2B, luamemo's engine, 2 threads | 12/12 | 14.7 % | 4.1 % | 4.1 % | 15.8 | 967 MB | 0 · 1 · 5 · 6 |

On more of the same notes E2B's answer was whole every time: 60 batches of six (keeps 14.2 %, invented 3.7 %) and 13 of
twenty, as maintenance builds them (6.4 %, 2.0 %). The peak grew to 1,110 MB over the 60 batches in one process, 62 MB of
it the engine's own and the rest pages of the model's file, which the system can take back; maintenance does one batch a
run.

The last column is one reading of the summaries with the models' names hidden, each marked with its worst fault. It is
a small sample, and the reader (an AI agent) knew one of E4B's reversals from the earlier reading.

### What a similarity threshold means (`eval/clustering_probe.lua`)

`memo consolidate` groups memories by **single link** (A~B and B~C put all three together, however unlike A
and C are); the digest groups by **pivot** (a memory joins the first group whose first member it matches, so a
group cannot chain). The probe asks both the same question on the same rows: 529 distinct memories (the
READMEs, instructions and notes of two projects — any group of two or more is a false merge), and for every
tenth one a near-duplicate (a sentence added) and a snapshot (its first three quarters, what the session hooks
save as a conversation grows) that should be grouped with it. EmbeddingGemma 2 with task prompts:

| threshold | consolidate: largest group · rows in mixed groups · copies found | digest: largest group · rows in mixed groups · near-duplicates / snapshots found |
|---|---|---|
| 0.75 | 529 · 529 · 100 % | 120 · 523 · 87 % / 89 % |
| 0.80 (the digest's default then) | 493 · 509 · 100 % | 36 · 467 · 89 % / 78 % |
| 0.85 (consolidate's default then) | 299 · 371 · 100 % | 9 · 309 · 100 % / 87 % |
| 0.90 | 5 · 77 · 100 % | 5 · 72 · 98 % / 98 % |
| 0.95 | 3 · 3 · 100 % | 3 · 3 · 100 % / 100 % |

The probe also asks the question that dedup (0.95), the miss signal (0.90) and the reinforce rule (0.75) all
ask — *is the nearest existing memory at least t similar?* — and counts how often a **distinct** memory is wrongly
matched against how often a near-duplicate or snapshot finds its own original:

| t | distinct memory wrongly matched | near-duplicate found | snapshot found |
|---|---|---|---|
| 0.75 (reinforce) | 99.5 % | 100 % | 100 % |
| 0.80 | 95.0 % | 100 % | 100 % |
| 0.85 | 69.8 % | 100 % | 100 % |
| 0.90 (miss) | 13.4 % | 100 % | 100 % |
| 0.93 | 2.3 % | 100 % | 100 % |
| 0.95 (dedup) | 0.7 % | 100 % | 100 % |
| 0.97 | 0.7 % | 100 % | 88.9 % |

At 0.75 nearly everything "matches" something, so a reinforce at that value reinforces whatever observation is
nearest; at 0.90 one write in eight that is not a duplicate would count as a missed search. The reinforce rule
compares a group with an observation about the same topic, which may legitimately be looser than "the same
memory"; the probe has duplicates and snapshots as ground truth, so it shows 0.75 is far too loose, not what the
right topical value is.

Both (they were the defaults when this was measured; since 0.5.2 every one of these thresholds follows the dedup
threshold — for this embedder 0.95, see below) were far below the point where "similar" means "the same memory" for this embedder: the memories
of one project are all about the same things, so their cosines sit high, and from 0.95 up only the copies are
grouped. The digest does not chain — its largest group at 0.80 is 36 — but it merges 467 of the 529 distinct
memories into groups of different ones, and misses a fifth of the snapshots it should group. Read it with the
caveat that these are documents of one project, not conversation transcripts (which are raw tier-0 rows and
were not read); the measurement says how close a project's own texts sit, not how a real conversation splits.

#### The value per embedder

"The same memory" is one definition with a value measured per embedder (`settings.SAME_MEMORY`; `MEMO_DEDUP_THRESHOLD`,
when set, wins): **the lowest threshold at which a distinct memory is wrongly matched at most 1 % of the time while a
near-duplicate and a snapshot are each found at least 95 % of the time** — the probe prints that line under its
table. Measured so far, on the same notes (plan Phase 3.5, 2026-11-27; 441 notes of 300 characters or more and 90
copies):

| embedder | t | wrongly matched | near-duplicate found | snapshot found | the value |
|---|---|---|---|---|---|
| EmbeddingGemma 2 (`gguf_ffi`) | 0.95 | 0.7 % | 100 % | 100 % | **0.95** |
| hash | 0.95 | 0.5 % | 100 % | 51.1 % | |
| hash | 0.90 | 0.7 % | 100 % | 97.8 % | **0.90** |
| static, potion-base-8M (plan Phase 5.4, 2026-12-05) | 0.93 | 2.3 % | 100 % | 100 % | |
| static, potion-base-8M | 0.95 | 0.7 % | 100 % | 100 % | **0.95** |
| static, potion-base-8M | 0.97 | 0.5 % | 100 % | 62.2 % | |

Short notes (40–299 characters) are measured apart, with `--min-chars 40 --max-chars 300`: there no threshold meets the
rule for any embedder (hash wrongly matches 1.2 % at every threshold — identical texts in the corpus — and finds
88–94 % of the copies at 0.90 against 18–29 % at 0.95; EmbeddingGemma 2 wrongly matches 2.4 % at 0.95; static
1.2 % from 0.90 up, its snapshots found 94 % at 0.90 and 41 % at 0.95), and 0.90 still serves hash better. An embedder with no entry gets 0.95 and `memo doctor` warns; to measure one:

```bash
MEMO_NO_MAINTENANCE=1 luajit eval/clustering_probe.lua --db bench-100k.db \
    --thresholds 0.85,0.88,0.9,0.92,0.95,0.97      # the corpus' own embedder; --embedder hash|static re-embeds every row
# --scopes repo:luamemo,repo:portfolio (the default: the notes of two projects) · --min-chars 300 · --max-chars N
```

and add its value to `settings.SAME_MEMORY` (with its match rule and what was measured).

### The search blend and the learned projection on static vectors (plan Phase 5.6)

**The blend** (`MEMO_HYBRID_WEIGHTS`, meaning vs words), swept on the golden set (`golden_run rank --set`, 46 usable
real searches) and LongMemEval `_s` (`--sweep-weights`, 500 questions), 2026-12-05:

| vector / fts | golden MRR, static | golden MRR, hash | LongMemEval `_s` R@1 / MRR, static | hash |
|---|---|---|---|---|
| 0.3 / 0.7 | 0.808 | 0.784* | 74.0 % / 0.818 | 55.4 % / 0.639 |
| 0.5 / 0.5 (hash's default since) | 0.819 | 0.784* | 73.6 % / 0.816 | 55.2 % / 0.638 |
| **0.7 / 0.3** (the default before; static's and every other embedder's still) | **0.821** | 0.741 | 72.6 % / 0.810 | 54.2 % / 0.632 |
| 0.9 / 0.1 | 0.804 | 0.758 | 68.2 % / 0.780 | 46.4 % / 0.577 |
| 1.0 / 0 | 0.789 | 0.781 | | |

\* clearly better than 0.7 / 0.3 (MRR +0.043, +0.004 to +0.094). For static 0.7 / 0.3 is right: the golden set is flat
from 0.5 to 0.8 and no point is clearly different, and LongMemEval moves by at most 0.008 MRR, so static keeps it.
For hash the golden set prefers 0.5 / 0.5, so all four public sets were run at 0.5 / 0.5 and 0.7 / 0.3 (the runners'
`--weights`) and compared per question: LongMemEval `_s` R@1 +1.0 (+0.2 to +2.0) and MRR +0.006 (+0.001 to +0.012),
LoCoMo R@1 +0.4 (−0.1 to +0.9) and R@10 +0.1, ConvoMem and the personalization set identical on every question. None
is worse, two are clearly better: **hash's default became 0.5 / 0.5** (owner, 2026-12-05; `settings.BLEND`), every
other embedder keeps 0.7 / 0.3.

**The learned projection** (`eval/projection_bench.lua --embedder static`, 4-fold cross-validation on the
personalization set, 36 queries): on static (256 dimensions) R@1 50.0 → 55.6 % (+5.6), MRR 0.653 → 0.695 (+0.042); on
hash (128) R@1 41.7 → 44.4 % (+2.8), MRR 0.557 → 0.542. The gain grows on the better base, but 36 queries can't show it
clearly (one question is 2.8 points). A score from a head as a learned-reranker feature was not tried: no scope on this
machine has the reranker training data (none has promoted one).

### A sentiment head on frozen vectors (`eval/nn/sentiment_head.lua`, plan Phase 5.5)

`luamemo/nn/head.lua` is a small classifier — multinomial logistic regression trained by SGD in pure Lua, soft targets,
a temperature fitted on held-out data — whose saved weights carry the embedding space they were trained in and are
refused in any other. Its first use is Phase 1's signal strength: how strongly a turn expresses a feeling. It learns
from public rated data (the owner's choice): **GoEmotions** (Google, Apache-2.0; 58,009 Reddit comments, 3–5 raters
each) and **DynaSent** v1.1 (Stanford, CC BY 4.0; about 120,000 sentences, 5 raters each, round 1 from Yelp reviews).
A text's target is how its raters split over negative / neutral / positive. The satisfaction ratings first planned
(USS) state no licence and are not used. The data lives in `eval-data/sentiment/` (DATA) with its checksums and
provenance; the script prints scores and counts, never a text. It writes only under DATA: a relative `--out`,
`--save` or `compare` path is taken under DATA, any other is refused before the work starts. `owner` also reads
`eval-data/golden-turns/`.

```bash
luajit eval/nn/sentiment_head.lua prepare                       # → prepared.jsonl (splits, rater targets, gold)
luajit eval/nn/sentiment_head.lua embed p8 static:potion-base-8M      # every text's vector (golden_run's SPEC: hash, static:DIR, gguf:PATH:DIM)
luajit eval/nn/sentiment_head.lua run p8 [--n 20000] [--on dev] [--out run_p8.json] [--save head_p8.json]
                                                                # train, temperature on dev, scores on test
luajit eval/nn/sentiment_head.lua curve p8 [--sizes 10,100,1000] [--seeds 5]   # accuracy by training size
luajit eval/nn/sentiment_head.lua compare run_a.json run_b.json # paired bootstrap of two runs' accuracy (eval/golden.lua's)
luajit eval/nn/sentiment_head.lua owner p8 static:potion-base-8M      # the owner's labelled turns: scored, never trained on
```

Training (`run`, `curve`, `owner`) takes `--epochs`, `--lr`, `--decay` and `--l2` (`luamemo/nn/head.lua`'s defaults
when unset; `--epochs` defaults to more passes for fewer texts, 10 to 200). An unknown flag, or a flag's value that
is not a number, is a usage error (exit 2).

Measured 2026-12-05 (test: 10,098 texts, 9,487 with a gold class; three classes, chance 0.33; training settings chosen
on the dev split):

| input | accuracy, 20,000 texts (5 seeds) | accuracy, all 159,398 | strength vs share of raters who felt something (ρ) |
|---|---|---|---|
| hash | 0.523 (seed 1) | 0.534 | 0.36 |
| static, potion-base-8M | 0.609 (0.596–0.616) | 0.614 | 0.49 |
| static, potion-base-32M | 0.632 (0.620–0.638) | 0.639 | 0.52 |
| EmbeddingGemma 2 (gguf) | 0.667 (0.644–0.677) | not embedded | 0.58 |

Paired on the same rows (seed 1): potion-32M − potion-8M +2.0 points (+1.3 to +2.7), EmbeddingGemma 2 − potion-8M +3.0
(+1.9 to +4.0), EmbeddingGemma 2 − potion-32M +1.0 (−0.0 to +2.0). Learning curve, potion-8M: 10 texts 0.37, 50 0.45,
150 0.51, 500 0.56, 1,000 0.58, 5,000 0.60 — most of what it learns, it learns by 1,000; EmbeddingGemma 2 needs about
150 before it learns at all, then climbs further (500 0.61, 1,000 0.64). Training 20,000 texts × 10 epochs on one core:
0.4 s (256 dimensions) to 1.0 s (768). Scoring a turn, potion-8M on one core: ready 16 ms, a short turn 1.0 ms, 270
words 3.8 ms; the head itself costs microseconds.

On the owner's 165 labelled turns ("should luamemo keep this?", 87 yes) — a test set only — the strength separates keep
from don't-keep with AUC 0.68 (0.60–0.76) for potion-8M (0.63 for potion-32M, 0.62 for EmbeddingGemma 2, 0.78 for hash,
whose strength follows length most). **The turn's length alone separates them with AUC 0.92 (0.87–0.95)**, and within
each half by length no head's strength is clearly better than chance: on these turns, sentiment adds nothing shown
beyond length. Phase 1 weighs that before it builds the score.

## Notes

- Decay weighting is on, as in normal use. But every memory of a question was
  written seconds before the search, so it moves no score that matters. Dedup is off
  (the runners append; MemBench turns it off), so every haystack session lands as its
  own memory.
- The runs are deterministic: the same luamemo, embedder and data give the same numbers.
  Before 0.5.2, a tie in the temporal leg's rank fusion was ordered by Lua's hash order,
  which changes per process; ConvoMem's R@1 moved by about 0.1–0.2 points between
  identical runs.
- Each question gets its own scope, isolated across questions and embedders.
- An embedder that rejects a session as too long gets it shortened and retried
  (the memory is flagged as truncated); one it still refuses is stored without a
  vector, found by its words only.
