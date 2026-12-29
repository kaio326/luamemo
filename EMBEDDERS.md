# Embedders — switch off `hash`

> **TL;DR:** the default `hash` embedder is a fallback, not a peer of a real
> embedding model. Switching to a real one is the single biggest accuracy lever
> luamemo has — see [RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md) for why.

**Don't want to read?** Run `memo calibrate` in your project. It looks at the
machine (GPU, RAM, Docker, a running Ollama or TEI, the in-process GGUF
embedder, the static embedder's model), picks the best embedder that **answers a real embedding here**, and
writes its settings into the project's `.luamemorc`. When it can't find a
working one, it says what to start. It writes a setting only when the project
doesn't have it yet: to change an embedder already recorded, use `memo config
set` (see [Switching embedders](#switching-embedders)) — re-running calibrate
leaves it as it is. Afterwards `memo ping` checks the embedder,
and `memo doctor` reports how well it fits your memories (how many were cut to
fit, row sizes).

Everything below is set with `memo config set NAME VALUE` (the project's
`.luamemorc`; `--user` for every project) — [SETTINGS.md](SETTINGS.md) has every
embedder setting.

---

## Why this matters

`hash` is feature hashing: fast, deterministic, nothing to install, no network —
and **semantically blind**. It sees `"deploy the app"` and `"ship to production"`
as nearly unrelated; a real embedder puts them side by side. That shows up in
the agent's prompt:

- **weak embedder** → the top K is unreliable → the agent either answers from
  the wrong memory or compensates by asking for K = 15 (wasted tokens);
- **real embedder** → the top K is trustworthy → a smaller K is safe
  (`memo tune-weights` measures it).

Every other lever multiplies the embedder's quality.

---

## The options

| Embedder | Runs | Quality | Setup |
|---|---|---|---|
| `hash` | in-process, pure Lua | lexical only | none (the default) |
| `static` (potion-base-8M-f16 / -q8) | in-process, pure Lua, no native code | word vectors: closer to meaning than hash, below a model that reads the sentence | `memo model install` (14.6 MB; 7.5 MB with under 1 GiB free) |
| `gguf_ffi` (EmbeddingGemma) | in-process, CPU (GPU optional) | semantic, bge-m3 class | a one-time runtime (prebuilt or built) + a ~300 MB model |
| Ollama `nomic-embed-text` | a local service | semantic, English-tuned, 2,048-token context | `ollama pull nomic-embed-text` |
| TEI `bge-m3` | a local service (GPU or CPU) | the best measured; 8,192 tokens, 100+ languages | one `docker run` |
| OpenAI, Voyage, Cohere, OpenAI-compatible | hosted | semantic | an API key in the vault |

On LongMemEval `_s` (n = 200), switching `nomic-embed-text` → `bge-m3` lifted
**R@5 from 81.5 % to 93.5 %** and **R@1 from 62 % to 80 %** with no other change
([eval/results/longmemeval.md](eval/results/longmemeval.md)).

---

## In-process: `static` (pure Lua, no native code)

A Model2Vec model: a table of one vector per token, learned from a sentence model (potion-base-8M was distilled from
BAAI/bge-base-en-v1.5 by Minish Lab, MIT). A text's vector is the mean of its tokens' vectors — the first 512 tokens —
so it knows what words mean but not what a sentence says: word order, negation and context are lost. It is what
Model2Vec computes, to a cosine of 1.0000000, read through luamemo's own tokenizer and weights reader; nothing native
is loaded, so it runs wherever luamemo does.

The static embedder has **no default model**: `memo calibrate` picks one for the machine, and records it in the
project's `.luamemorc`; with `MEMO_EMBEDDER=static` and no `MEMO_STATIC_MODEL` it refuses to start and says to run
`memo calibrate`. Two copies luamemo made of potion-base-8M are listed for it, both with the vocabulary in a compact
form (`tokenizer.wordpiece`) and both made by `eval/release/static_copy.lua` — byte for byte the same files each
time it is run:

- **potion-base-8M-f16**, the table in half precision: half the download (14.6 MB, not 29.5) and about half the
  memory (17.5 MB with every vector read, not 32); its vectors are within 3·10⁻⁸ of the full-precision model's in cosine (8,472 real memories, 20,000
  LongMemEval turns, 2,000 tokenizer test strings), the golden set's searches return the same top 20.
- **potion-base-8M-q8**, each row as 8-bit whole numbers times one scale: a quarter of the download (7.5 MB) and the
  least memory (10 MB with every vector read, against 17.5 MB for f16); its vectors are within 8·10⁻⁵ of the
  full-precision model's in cosine (the same texts), and the golden set's scores are the same to the last digit
  (every query's best answer is the same; 27 of 50 top-20 lists are identical, the rest differ lower down).

calibrate picks **q8 when the machine reports less than 1 GiB of memory available**, f16 otherwise — and f16 when it
can't tell (macOS reports no available memory to read); a listed static model already installed and answering is kept
rather than downloading another, and a model the project names is kept. `memo model install` with no name goes by
the free memory only (q8 under 1 GiB, f16 otherwise): unlike calibrate, it does not look at what is installed or
set. The same-memory threshold is 0.95 for both, measured as for the full-precision model.
Both start sooner than the full-precision model: reading `tokenizer.wordpiece` instead of parsing `tokenizer.json`
takes a fresh process from loading the model to its first vector in about 8 ms instead of 14. The full-precision **potion-base-8M** stays listed (a project that names it keeps it) and is never
picked. The three are separate embedding spaces, so moving from one to another is a `memo reembed --all`, like any
change of model.

```bash
memo model install                       # the pick for this machine: from luamemo's GitHub releases, every file's SHA-256 checked
memo config set MEMO_EMBEDDER static
memo config set MEMO_STATIC_MODEL potion-base-8M-f16     # (or -q8) or a Model2Vec folder's path (below)
memo config set MEMO_EMBED_DIM 256
memo reembed --all
```

`memo calibrate` does this when no GGUF model or embedding service is set up (it asks before downloading).
A model of your own is a folder's path — anything with a `/` in it (`./my-model`, not `my-model`, which is taken for
a listed name) — holding what luamemo can read: `model.safetensors` with one F32 or F16 `embeddings` table, or an I8
one with its `scales` (one F32 per row: a value is the byte times its row's scale) — one row per token id; a model
with a per-token `weights` table, or BF16 rows, is refused — a `tokenizer.json` with BERT's
uncased WordPiece (BertNormalizer with lowercase, BertPreTokenizer; another tokenizer is refused) — or its compact
`tokenizer.wordpiece`, read first when the folder has one — and optionally `config.json` (`normalize`). Its
dimension is the table's width.
Measured against hash with its own blend (0.5 / 0.5 since plan Phase 5.6; 95 % paired intervals; English text):

| | hash | static (potion-base-8M) | difference |
|---|---|---|---|
| Golden set, 46 real searches: MRR | 0.784 | 0.821 | +0.036 (−0.047 to +0.119) |
| Golden set: R@1 | 67.4 % | 73.9 % | +6.5 (−6.5 to +21.7) |
| LongMemEval `_s` (500): R@1 | 55.2 % | 71.8 % | |
| LoCoMo (1,986 questions): R@10 | 82.6 % | 84.5 % | +1.9 (0.0 to +3.8) |
| ConvoMem (2,478): R@1 | 82.9 % | 82.4 % | −0.5 (−2.2 to +1.2) |
| Personalization (36): R@1 | 58.3 % | 61.1 % | +2.8 (−13.9 to +19.4) |
| On one core: ready · a short text · 270 words | 1.6 ms · 0.14 ms · 0.9 ms | 16 ms · 1.1 ms · 3.4 ms | |
| Memory it adds to the process: after one text · with every vector read | 0.2 MB | 3 MB · 32 MB (the f16 copy: 7 · 17.5 MB, the q8 copy: 5 · 10 MB) | |

(The quality rows were measured on potion-base-8M; the f16 and q8 copies give the same golden-set scores. The cost
row is the full-precision model's, measured for plan Phase 5.4; the copies start quicker, as above; an embed of 270
words takes the f16 copy about 8 % longer — each value is widened from half precision through a table — and the q8
copy about as long as the full-precision model.)

Its "same memory" threshold is 0.95, measured as hash's was. A text longer than 512 tokens is embedded from its start
(the row is marked truncated); embedding it in 512-token pieces and averaging them did not help on the golden set
(MRR −0.010 weighted by length, −0.064 unweighted), nor did reading every token (−0.023).

**Good at:** finding a memory that says the same thing in other words ("the deploy waits for the migration" for "do
we migrate before restarting?"); a word it doesn't know whole is split into pieces it does; cheap enough to embed
every write and every search with nothing installed but 14.6 MB (7.5 MB). **Bad at:** anything a sentence says through its
order — "A replaced B" and "B replaced A" get the same vector, and "not" barely moves it; languages other than English (the vocabulary is English
BERT's: Portuguese and the like split into many pieces, CJK into single characters); and long memories, cut at 512
tokens. A model that reads the sentence (the GGUF embedder, an embedding service) does better on all of these; static
is the step between hash and those, for a machine that can't run them. Against luamemo's own gate for a default
embedder (G-EMB) it passes every line but one: against hash's improved 0.5 / 0.5 blend, LoCoMo R@10 is no longer
*clearly* better (+1.9 points, 0.0 to +3.8); against the old blend it passed (+2.0, +0.1 to +3.9).

**Security:** model weights are data, never code. A model luamemo lists is downloaded only from luamemo's own GitHub
releases and kept only when every file matches the SHA-256 this install ships; any model folder — listed or your own —
is read by a weights parser that checks the header's size, every tensor's type, shape and offsets against the file
before it touches a byte of data, and refuses anything else (a hostile-file test suite runs with every test run,
including 300 random corruptions of a valid header); the tokenizer file is parsed as JSON and refused unless it is
BERT's WordPiece with BERT's uncased normalizer, and every added token is checked (a `tokenizer.wordpiece` has every
field and every token checked the same way: counts, ids, duplicates, line endings). A row's values are checked
before they are used, and an F16 table's values are never read as floats from the file at all: each half is widened
through a table luamemo builds itself. Nothing in a model folder is ever run.

---

## In-process: `gguf_ffi` (no service)

A GGUF embedding model runs inside luamemo's own process through LuaJIT's FFI and
a small C shim over llama.cpp — no HTTP service, no vendor API, weights you keep.
The default model is **EmbeddingGemma 2** (768 dimensions, 8K-token context; it needs
the llama.cpp of luamemo 0.5.2 or newer) with its task prompts (`MEMO_EMBED_PROMPTS=auto`).
**EmbeddingGemma-300M**, the default before, is still found and works as it did (2K
context, no prompts); any llama.cpp-compatible GGUF embedding model works. Measured on
the same suites (R@1 / miss rate; [eval/README.md](eval/README.md#results)):

| | EmbeddingGemma 2 + prompts | EmbeddingGemma-300M |
|---|---|---|
| LoCoMo | 61.2 % / 6.6 % | 59.0 % / 6.9 % |
| ConvoMem | 93.6 % / 3.5 % | 92.0 % / 3.5 % |
| Code map | 55.0 % / 12.5 % | 52.5 % / 7.5 % |

Without its prompts EmbeddingGemma 2 is worse than the 300M model (LoCoMo R@1 48.6 %).
It costs about 2.5× the CPU time to embed a long text.

`memo calibrate` picks it only once it actually works on the machine (the
runtime installed, model present, a test embedding succeeds). Until then it
configures a working embedder and prints this setup as an optional upgrade.

The runtime — `gguf_shim.so` and the llama.cpp libraries — comes prebuilt with
each release for Linux x86_64 (a CPU with AVX2) and macOS arm64: `memo calibrate`
offers it, or run `memo gguf install`. It is downloaded from the release's GitHub
assets, checked against the SHA-256 the installed rock ships, unpacked into
`~/.local/share/luamemo/native/<version>-<platform>/` and recorded as
`MEMO_GGUF_SHIM` in `~/.luamemorc`. `memo gguf status` shows what is in use.
Elsewhere (or with a CUDA build), step 1 builds it — a C toolchain and cmake, and
the llama.cpp release luamemo is tested against (Linux and macOS: CI builds it from
source on both). The script is `gguf/build.sh` in a
checkout or the plugin, and `memo gguf status` prints its path in an install; it
writes `~/.local/share/luamemo/native/gguf_shim.so` (no root needed), where luamemo
looks when `MEMO_GGUF_SHIM` is not set. A `MEMO_GGUF_SHIM` recorded by
`memo gguf install` wins over it: `memo config unset --user MEMO_GGUF_SHIM` to use the
build (`memo gguf status` says which is in use). The `sed` form below works when
`memo gguf status` prints a path on its `build:` line:

```bash
# 1. the runtime: memo gguf install — or llama.cpp (shared libraries) and the shim
git clone --depth 1 --branch b11829 https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -B ~/llama.cpp/build -S ~/llama.cpp -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
      -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ~/llama.cpp/build --target llama -j
LLAMA_DIR=~/llama.cpp bash "$(memo gguf status | sed -n 's/^ *build: *//p')"   # or gguf/build.sh in a checkout

# 2. the model (~300 MB)
mkdir -p ~/models && curl -sL -o ~/models/embeddinggemma-2-Q8_0.gguf \
  https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-Q8_0.gguf

# 3. check: the GGUF line must say "ready"
memo calibrate --probe-only

# 4. switch the project, then re-embed what is stored
memo config set MEMO_EMBEDDER gguf_ffi
memo config set MEMO_GGUF_MODEL ~/models/embeddinggemma-2-Q8_0.gguf
memo config set MEMO_EMBED_DIM 768
memo config set MEMO_EMBED_MAX_CHARS 24000
memo config set MEMO_EMBED_PROMPTS auto
memo config unset MEMO_EMBEDDER_URL
memo reembed --all
```

`MEMO_GGUF_NGL` offloads layers to a GPU when llama.cpp is built with CUDA
(`-DGGML_CUDA=ON`; `-1` offloads them all); `MEMO_GGUF_NCTX` sets the context
(unset: the model's trained length, at most 8,192 — EmbeddingGemma 2 reads 8K, the 300M model 2K). `--no-gguf`
keeps calibrate from suggesting it.

On a GPU, storing pays off and searching doesn't. Measured on an RTX 2060: a
900-token memory embeds in 0.07 s instead of 1.8 s on 12 CPU cores. A short query
takes 50–80 ms instead of 20–30 ms, because each GPU call has a fixed overhead.
The GPU's vectors differ slightly from the CPU's (cosine ≈ 0.9995): re-embed
(`memo reembed --all`) after switching. Under WSL, build against NVIDIA's CUDA
toolkit only. A distribution's `nvidia-cuda-toolkit` package can pull in Linux
driver libraries (`libcuda1`) that shadow the Windows driver's in
`/usr/lib/wsl/lib`.

---

## Ollama + `nomic-embed-text` (local, free)

```bash
ollama pull nomic-embed-text          # Linux: curl -fsSL https://ollama.com/install.sh | sh
memo config set MEMO_EMBEDDER_ADAPTER ollama
memo config set MEMO_EMBEDDER_URL http://localhost:11434/api/embeddings
memo config set MEMO_EMBEDDER_MODEL nomic-embed-text
memo config set MEMO_EMBED_DIM 768
memo ping --embedder
```

> **Don't run `bge-m3` on Ollama.** Ollama's `bge-m3` returns NaN embeddings on
> long inputs (issues #15582, #14657, #11856, #9639). Use TEI for it.

## TEI + `bge-m3` (the best measured)

[text-embeddings-inference](https://github.com/huggingface/text-embeddings-inference):

```bash
docker run -d --name tei-embed --gpus all -p 127.0.0.1:8081:80 \
  -e MODEL_ID=BAAI/bge-m3 -e DTYPE=float16 \
  -e MAX_BATCH_TOKENS=7168 -e AUTO_TRUNCATE=true \
  ghcr.io/huggingface/text-embeddings-inference:1.7

memo config set MEMO_EMBEDDER_ADAPTER tei
memo config set MEMO_EMBEDDER_URL http://127.0.0.1:8081/embed
memo config set MEMO_EMBEDDER_MODEL BAAI/bge-m3
memo config set MEMO_EMBED_DIM 1024
```

Turing GPUs (RTX 20xx, sm_75) use the `:turing-1.7` image; CPU-only hosts
`:cpu-1.7` without `--gpus`. With fp16 it needs ~2 GB of VRAM. `MAX_BATCH_TOKENS`
must be at least the token count of the longest input, or TEI stalls the request
without an error: 7168 is the ceiling on a 6 GB GPU (raise it to 8192 on 8 GB or
more), and `AUTO_TRUNCATE=true` cuts the tail of a longer input instead of
hanging. Lower it only together with a lower `MEMO_EMBED_MAX_CHARS`. A reference
compose file is in
[eval/sidecars/](eval/sidecars/docker-compose.yml) ([notes](eval/sidecars/tei.md)).
calibrate finds a running TEI container by itself.

> **No `noop` reranker on top of bge-m3**: with a strong embedder the
> word-overlap pass shuffles good candidates down (R@1 −7.5 points measured).

## Hosted: OpenAI, Voyage, Cohere

The API key goes into the vault, never into a settings file:

```bash
memo secret-store openai --desc "OpenAI API key"      # prompts, no echo
memo config set MEMO_EMBEDDER_ADAPTER openai
memo config set MEMO_EMBEDDER_URL https://api.openai.com/v1/embeddings
memo config set MEMO_EMBEDDER_MODEL text-embedding-3-small
memo config set MEMO_EMBED_DIM 1536                    # text-embedding-3-large: 3072
memo config set MEMO_EMBEDDER_HEADERS '{"Authorization": "Bearer {secret:openai}"}'
```

`{secret:openai}` is read from the vault when each request is made and masked
in errors; `memo config set` refuses a header holding a key in plain text. If
calibrate meets an embedder that answers 401 / 403, it prints this recipe.

| Adapter | Typical model / dimension | Notes |
|---|---|---|
| `openai` | `text-embedding-3-small` / 1536 | |
| `openai_compatible` | any | vLLM, LM Studio, … — the OpenAI request shape |
| `voyage` | `voyage-3` / 1024 | `MEMO_EMBEDDER_INPUT_TYPE` |
| `cohere` | `embed-english-v3.0` / 1024 | `MEMO_EMBEDDER_INPUT_TYPE` (default `search_document`) |
| `generic` | any | `POST {"text": …}` → `{"vector": […]}` — e.g. [examples/python_embedder](examples/python_embedder/) |
| `anthropic`, `deepseek` | — | placeholders: no embeddings API yet |

A provider that isn't listed: copy `luamemo/adapters/generic.lua` and change its
two functions (`build_request`, `parse_response`).

---

## Startup check

With any embedder but `hash`, luamemo embeds the word `"probe"` at startup and
checks the vector's size against `MEMO_EMBED_DIM`; a wrong URL, key, model or
dimension fails there with a clear message (the dimension one says the
`memo config set` that fixes it). While the embedder is down, luamemo retries it at
most every `MEMO_ENSURE_READY_RETRY_SECS` (10) instead of on every call;
`MEMO_SKIP_EMBED_PROBE=true` skips the startup check (offline tests, a slow
GPU sidecar).

## Inputs too long for the model

Most models have a context limit (nomic-embed-text 2,048 tokens; bge-m3 8,192;
OpenAI 8,191). When an embedder rejects an input as too long, luamemo halves it
and retries (a few times, never below 256 characters), flags the memory
`was_truncated` and keeps its full text; if the embedder still refuses, the
memory is stored without a vector — found by its words — and the write says so.
Nothing is dropped.

`MEMO_EMBED_MAX_CHARS` cuts text up front instead (calibrate sets it to fit the
model it picks):

| Embedder | `MEMO_EMBED_MAX_CHARS` |
|---|---|
| `nomic-embed-text` | 6000 |
| `bge-m3` (TEI) | 24000 |
| `text-embedding-3-*` | 24000 |
| `voyage-3` | 90000 |
| `embed-english-v3.0` | 1500 |

`memo doctor` counts the truncated memories (and exits non-zero above 10 %);
`MEMO_CORPUS_HEALTH_CHECK=true` prints its warning at startup. Many truncated
memories mean the model's context is too small for what you store.

A memory is also stored without a vector, and counted there, when the server's answer
for it has a value that is no usable number (some send null for NaN). The write says
"the server's vector has no usable number". Repair or change the server, then
`memo reembed --all` gives these memories their vectors.

---

## Switching embedders

A database holds **one embedding space**: vectors from two models never compare,
even at the same dimension. The first vector stored fixes the database's
dimension, and a vector of another size is refused with the fix:

```
this database holds 384-dimension vectors and the embedder gave 768 — use the
database's embedder, or move the database to this one with `memo reembed --all`
```

To switch, change the settings, then:

```bash
memo reembed --all            # every scope (an org replica re-syncs by itself)
memo reembed --scope repo:x   # or one scope at a time; --dry-run counts first
```

Each memory's vector is rebuilt from its stored text — nothing is lost. Once no
vector of the old size is left, the database takes the new dimension. Until
then, memories not re-embedded yet are still found by their words. A model with
the **same** dimension isn't refused, but its old vectors are just as stale:
re-embed then too. `memo config set` reminds you whenever an embedder setting
changes; restart the MCP server in your client so it picks the new settings up
(`memo mcp` reads `.luamemorc` when it starts).

## Checking the switch

1. Before switching, pick a query whose right answer you know and note the top 5
   of `memo search`.
2. Switch and re-embed.
3. Run it again: the top 5 should now hold memories that say the same thing in
   other words (synonyms, paraphrases).
4. `memo tune-weights --scope your_scope` — with a real embedder, recall
   usually climbs sharply, and the best blend may move toward `vector`.

`memo embed "deploy the app" --compare-to "ship to production"` shows how close
two phrasings are to the embedder.

> [eval/results/recall_bench.md](eval/results/recall_bench.md) has a
> reproducible run on a 33-question paraphrased corpus: `hash` →
> `nomic-embed-text` lifts R@1 from 63.6 % to 84.8 %.

---

## Lever order

| # | Lever | Where |
|---|---|---|
| 1 | A real embedder | **this file** |
| 2 | Scope writes properly | [RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md) |
| 3 | `since` / `until` | [RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md) |
| 4 | Tune the blend (`memo tune-weights`) | [RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md) |
| 5 | A reranker | [RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md) |
