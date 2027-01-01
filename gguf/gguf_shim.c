/* gguf_shim.c — thin, stable C shim over llama.cpp for in-process embedding.
 *
 * Purpose: expose a small C API — embedding (lmembed_*), generation (lmgen_*) and the
 * runtime's controls (lmrt_quiet, the thread setters) — so LuaJIT's FFI binds primitives only,
 * never llama.cpp's version-fragile parameter/batch structs (those live inside
 * this shim, compiled against the real llama.h so their layout is always right).
 * A symbol, once shipped, is kept: luamemo detects an older shim by the symbols it lacks.
 *
 * The "one native library" is llama.cpp (libllama + libggml); this shim is the
 * glue. Loads ANY llama.cpp-compatible GGUF embedding model (recommended default
 * EmbeddingGemma-300M, but swappable), mean-pools the token embeddings, and
 * L2-normalises the result.
 *
 * Build (see gguf/build.sh):
 *   cc -O2 -fPIC -shared gguf_shim.c -o gguf_shim.so \
 *      -I<llama.cpp>/include -I<llama.cpp>/ggml/include \
 *      -L<llama.cpp>/build/bin -lllama -lggml-base -lm
 */
#include "llama.h"
#include "gguf.h"   /* (libggml-base: reading a file's metadata without loading it) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct {
    struct llama_model       * model;
    struct llama_context     * ctx;
    const struct llama_vocab * vocab;
    int                        n_embd;
    int                        last_truncated;   /* the last lmembed_embed input exceeded n_ctx */
} lmembed_t;

static int g_backend_ready = 0;

/* ======================================================================
 * Runtime controls (plan Phase 3.2): the log, threads.
 * ==================================================================== */

static double now_epoch(void);
/* The deadline of the timed completion in progress (0: none). Past it, the errors llama.cpp
 * logs are its own report of the abort luamemo asked for ("failed to compute graph …"), not
 * a failure: they are dropped too. */
static double g_abort_after = 0.0;

/* llama.cpp's log, quiet: only errors reach stderr (a model that fails to load says why);
 * the rest — every load's metadata dump, "decode: …", "repack …" — is dropped. */
static void quiet_log(enum ggml_log_level level, const char * text, void * data) {
    (void) data;
    if (level != GGML_LOG_LEVEL_ERROR || !text) return;
    if (g_abort_after > 0 && now_epoch() >= g_abort_after) return;
    fputs(text, stderr);
}

/* on != 0: quiet (above); 0: llama.cpp's own log on stderr again. */
void lmrt_quiet(int on) {
    llama_log_set(on ? quiet_log : NULL, NULL);
}

/* The threads a context computes with: n for one token at a time, n_batch for a prompt or a
 * batch. A value <= 0 keeps the current one. */
static void set_threads(struct llama_context * ctx, int n, int n_batch) {
    if (!ctx) return;
    int32_t cur = llama_n_threads(ctx), cur_b = llama_n_threads_batch(ctx);
    llama_set_n_threads(ctx, n > 0 ? n : cur, n_batch > 0 ? n_batch : cur_b);
}

/* The wall clock, in seconds since the epoch (the deadline's unit). */
static double now_epoch(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec / 1e9;
}

/* The tokens of `text` in a buffer of their own (*toks, for the caller to free) → how many; 0, with *toks NULL: none,
 * or no memory. Two passes: the first only counts. The buffer must hold EVERY token — given less, llama_tokenize fills
 * nothing. */
static int32_t tokens_of(const struct llama_vocab * vocab, const char * text, bool parse_special, llama_token ** toks) {
    const int32_t len = (int32_t) strlen(text);
    const int32_t need = -llama_tokenize(vocab, text, len, NULL, 0, true, parse_special);
    *toks = need > 0 ? (llama_token *) malloc(sizeof(llama_token) * need) : NULL;
    int32_t n = *toks ? llama_tokenize(vocab, text, len, *toks, need, true, parse_special) : 0;
    if (n > 0) return n;
    free(*toks);
    *toks = NULL;
    return 0;
}

/* The most tokens one call may hand llama.cpp: with more it ends the PROCESS (a GGML_ASSERT), it returns no error. Not
 * the context alone: llama.cpp rounds that up to a multiple of 256, and the batch stays what was asked for. */
static int32_t most_tokens(const struct llama_context * ctx) {
    const uint32_t n_ctx = llama_n_ctx(ctx), n_batch = llama_n_batch(ctx);
    return (int32_t) (n_ctx < n_batch ? n_ctx : n_batch);
}

/* Load a GGUF embedding model. CPU only (n_gpu_layers = 0). Returns an opaque
 * handle, or NULL on failure. n_ctx <= 0: the context the model was trained with,
 * at most 8192 (EmbeddingGemma-300M 2048, EmbeddingGemma 2 8192). */
void * lmembed_load(const char * path, int n_ctx, int n_gpu_layers) {
    if (!g_backend_ready) { llama_backend_init(); g_backend_ready = 1; }

    struct llama_model_params mp = llama_model_default_params();
    /* n_gpu_layers: 0 = CPU (default), N = offload N layers, <0 = all layers.
     * Harmless on a CPU-only libllama (ignored — no GPU backend registered). */
    mp.n_gpu_layers = (n_gpu_layers >= 0) ? n_gpu_layers : 999;
    struct llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) return NULL;

    struct llama_context_params cp = llama_context_default_params();
    cp.embeddings   = true;
    if (n_ctx <= 0) {
        int32_t trained = llama_model_n_ctx_train(model);
        n_ctx = (trained > 0 && trained < 8192) ? trained : 8192;
    }
    cp.n_ctx        = (uint32_t) n_ctx;
    cp.n_batch      = cp.n_ctx;
    cp.n_ubatch     = cp.n_ctx;
    cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;   /* EmbeddingGemma uses mean pooling */

    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return NULL; }

    lmembed_t * h = (lmembed_t *) malloc(sizeof(lmembed_t));
    if (!h) { llama_free(ctx); llama_model_free(model); return NULL; }
    h->model  = model;
    h->ctx    = ctx;
    h->vocab  = llama_model_get_vocab(model);
    /* The embedding's width: after the model's projection when it has one (EmbeddingGemma
     * 2: 512 inside, 768 out) — the hidden width alone took its first 512 values. */
    h->n_embd = llama_model_n_embd_out(model);
    if (h->n_embd <= 0) h->n_embd = llama_model_n_embd(model);
    h->last_truncated = 0;
    return h;
}

int lmembed_dim(void * handle) {
    return handle ? ((lmembed_t *) handle)->n_embd : -1;
}

/* Embed `text` into `out` (up to max_dim floats). Returns the number of floats
 * written (the embedding dim), or -1 on failure. Output is L2-normalised.
 * Input longer than the context is embedded from the first tokens it holds
 * (most_tokens), and lmembed_last_truncated() then returns 1. */
int lmembed_embed(void * handle, const char * text, float * out, int max_dim) {
    if (!handle || !text || !out) return -1;
    lmembed_t * h = (lmembed_t *) handle;
    const int32_t most = most_tokens(h->ctx);
    h->last_truncated = 0;

    llama_token * toks;
    int32_t n = tokens_of(h->vocab, text, false, &toks);
    if (n == 0) return -1;
    if (n > most) { n = most; h->last_truncated = 1; }   /* keep the first ones */

    struct llama_batch batch = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; i++) {
        batch.token[i]      = toks[i];
        batch.pos[i]        = i;
        batch.n_seq_id[i]   = 1;
        batch.seq_id[i][0]  = 0;
        batch.logits[i]     = 1;                    /* all tokens pooled (MEAN) */
    }
    batch.n_tokens = n;

    /* An encoder model, or a context with no KV memory (a non-causal embedding model such as
     * EmbeddingGemma: llama.cpp gives it none), is encoded; llama_decode would only log
     * "cannot decode batches with this context (calling encode() instead)" and do the same. */
    int32_t rc = (llama_model_has_encoder(h->model) || llama_get_memory(h->ctx) == NULL)
        ? llama_encode(h->ctx, batch)
        : llama_decode(h->ctx, batch);
    if (rc != 0) { llama_batch_free(batch); free(toks); return -1; }

    const float * emb = llama_get_embeddings_seq(h->ctx, 0);
    if (!emb) emb = llama_get_embeddings(h->ctx);
    if (!emb) { llama_batch_free(batch); free(toks); return -1; }

    int d = h->n_embd;
    if (d > max_dim) d = max_dim;
    double ss = 0.0;
    for (int i = 0; i < h->n_embd; i++) ss += (double) emb[i] * (double) emb[i];
    double inv = (ss > 0.0) ? 1.0 / sqrt(ss) : 1.0;
    for (int i = 0; i < d; i++) out[i] = (float) (emb[i] * inv);

    llama_batch_free(batch);
    free(toks);
    return d;
}

/* 1 when the last lmembed_embed input was cut to the context length, else 0. */
int lmembed_last_truncated(void * handle) {
    return handle ? ((lmembed_t *) handle)->last_truncated : 0;
}

void lmembed_free(void * handle) {
    if (!handle) return;
    lmembed_t * h = (lmembed_t *) handle;
    llama_free(h->ctx);
    llama_model_free(h->model);
    free(h);
}

/* The embedder's threads (set_threads above). */
void lmembed_set_threads(void * handle, int n, int n_batch) {
    if (handle) set_threads(((lmembed_t *) handle)->ctx, n, n_batch);
}

/* ======================================================================
 * Generation (Phase 9 — in-process sensing / "dreams" extraction).
 * A SEPARATE handle for a small generative GGUF (instruct model). Greedy /
 * deterministic decoding so extraction is reproducible. Loaded on-demand.
 * ==================================================================== */

typedef struct {
    struct llama_model       * model;
    struct llama_context     * ctx;
    const struct llama_vocab * vocab;
    struct llama_sampler     * smpl;
} lmgen_t;

void * lmgen_load(const char * path, int n_ctx, int n_gpu_layers) {
    if (!g_backend_ready) { llama_backend_init(); g_backend_ready = 1; }

    struct llama_model_params mp = llama_model_default_params();
    /* n_gpu_layers: 0 = CPU, N = offload N layers, <0 = all. A 4B instruct model
     * fits comfortably on a 6GB GPU and extracts far more reliably than 1B-CPU.
     * Harmless on a CPU-only libllama (ignored). */
    mp.n_gpu_layers = (n_gpu_layers >= 0) ? n_gpu_layers : 999;
    struct llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) return NULL;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = (n_ctx > 0) ? (uint32_t) n_ctx : 4096u;
    cp.n_batch = cp.n_ctx;

    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return NULL; }

    struct llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());   /* deterministic argmax */

    lmgen_t * h = (lmgen_t *) malloc(sizeof(lmgen_t));
    if (!h) { llama_sampler_free(smpl); llama_free(ctx); llama_model_free(model); return NULL; }
    h->model = model; h->ctx = ctx; h->vocab = llama_model_get_vocab(model); h->smpl = smpl;
    return h;
}

/* llama.cpp asks this between the steps of a computation: true stops it (llama_decode then
 * returns 2). `data` is the deadline (seconds since the epoch). */
static bool past_deadline(void * data) {
    return now_epoch() >= *(const double *) data;
}

/* How many tokens `prompt` is → the count, or -1 on failure; the most a prompt may be in *most (when not NULL).
 * lmgen_complete2 fails on a longer one; the caller asks here first, to shorten it or to say both numbers. */
int lmgen_tokens(void * handle, const char * prompt, int * most) {
    if (!handle || !prompt) return -1;
    lmgen_t * h = (lmgen_t *) handle;
    if (most) *most = most_tokens(h->ctx);
    llama_token * toks;
    int32_t n = tokens_of(h->vocab, prompt, true, &toks);
    free(toks);
    return n > 0 ? n : -1;
}

/* Greedily complete `prompt` into `out` (NUL-terminated, up to max_out-1 bytes), stopping
 * at the wall-clock `deadline_epoch` (seconds since the epoch; <= 0: none) — between tokens,
 * and inside the prompt's computation, which takes seconds for a long prompt on a CPU.
 * Returns the number of bytes written, or -1 on failure (a prompt longer than lmgen_tokens'
 * *most is one); `*stopped` (when not NULL) is 1 when the deadline cut the answer short — what
 * was written is then a fragment, for the caller to discard — else 0. KV cache is cleared each
 * call so completions are independent. */
int lmgen_complete2(void * handle, const char * prompt, char * out, int max_out, int max_tokens,
                    double deadline_epoch, int * stopped) {
    if (stopped) *stopped = 0;
    if (!handle || !prompt || !out || max_out < 1) return -1;
    lmgen_t * h = (lmgen_t *) handle;
    out[0] = '\0';
    const int timed = deadline_epoch > 0;
    double deadline = deadline_epoch;
    /* How the prompt's computation ended. `cut`: the deadline stopped the call — set at every stop point, and written
     * to *stopped once, at the end: a fragment must never come back unmarked. */
    enum { PROMPT_FAILED, PROMPT_CUT, PROMPT_DONE } prompt_state = PROMPT_FAILED;
    int cut = 0, out_len = 0;

    if (timed && now_epoch() >= deadline) cut = 1;
    else {
        llama_set_abort_callback(h->ctx, timed ? past_deadline : NULL, timed ? &deadline : NULL);
        g_abort_after = timed ? deadline : 0.0;
        llama_memory_clear(llama_get_memory(h->ctx), true);   /* fresh context per call */

        llama_token * toks;
        int32_t np = tokens_of(h->vocab, prompt, true, &toks);
        if (np > 0 && np <= most_tokens(h->ctx)) {
            struct llama_batch batch = llama_batch_get_one(toks, np);
            int32_t d = llama_decode(h->ctx, batch);
            if (d == 2 && timed) prompt_state = PROMPT_CUT;   /* aborted at the deadline */
            else if (d == 0) prompt_state = PROMPT_DONE;
        }
        free(toks);
        if (prompt_state == PROMPT_CUT) cut = 1;

        if (prompt_state == PROMPT_DONE) {
            if (max_tokens <= 0) max_tokens = 256;
            for (int i = 0; i < max_tokens; i++) {
                if (timed && now_epoch() >= deadline) { cut = 1; break; }
                llama_token tok = llama_sampler_sample(h->smpl, h->ctx, -1);
                if (llama_vocab_is_eog(h->vocab, tok)) break;
                char piece[512];
                int32_t pn = llama_token_to_piece(h->vocab, tok, piece, (int32_t) sizeof(piece), 0, false);
                if (pn > 0) {
                    if (out_len + pn >= max_out) break;
                    memcpy(out + out_len, piece, (size_t) pn);
                    out_len += pn;
                }
                llama_token one = tok;
                struct llama_batch b1 = llama_batch_get_one(&one, 1);
                int32_t d = llama_decode(h->ctx, b1);
                if (d == 2 && timed) { cut = 1; break; }
                if (d != 0) break;
            }
        }
        llama_set_abort_callback(h->ctx, NULL, NULL);
        g_abort_after = 0.0;
    }
    if (stopped) *stopped = cut;
    if (!cut && prompt_state == PROMPT_FAILED) return -1;
    out[out_len] = '\0';
    return out_len;
}

/* lmgen_complete2 with no deadline (the symbol luamemo called before 3.2; kept, so a Lua
 * side that predates the deadline still runs). */
int lmgen_complete(void * handle, const char * prompt, char * out, int max_out, int max_tokens) {
    return lmgen_complete2(handle, prompt, out, max_out, max_tokens, 0.0, NULL);
}

/* The generator's threads (set_threads above). */
void lmgen_set_threads(void * handle, int n, int n_batch) {
    if (handle) set_threads(((lmgen_t *) handle)->ctx, n, n_batch);
}

/* The chat template the model ships (its GGUF's tokenizer.chat_template), or NULL. The
 * caller picks the turn markup from it — Gemma 4's `<|turn>` is not Gemma 1–3's
 * `<start_of_turn>`, and llama_chat_apply_template knows only the latter. */
const char * lmgen_chat_template(void * handle) {
    if (!handle) return NULL;
    return llama_model_chat_template(((lmgen_t *) handle)->model, NULL);
}

/* The chat template of the model at `path`, read from the GGUF header alone (no weights, no
 * tokenizer: gemma-4 E4B in 0.09 s, where a vocab_only load took 0.5–0.65 s) — for a check made
 * before a model is loaded (memo doctor, and which format a prompt is written in).
 * Returns the template's length in bytes (0: the model has none) and copies it into `out`,
 * NUL-terminated, when it fits (length < max_out); a longer one is not copied, and the caller
 * asks again with a buffer of length + 1. -1: the file can't be read as a GGUF. */
int lmgen_template_of(const char * path, char * out, int max_out) {
    if (!path || !out || max_out < 1) return -1;
    struct gguf_init_params gp = { /* .no_alloc = */ true, /* .ctx = */ NULL };
    struct gguf_context * g = gguf_init_from_file(path, gp);
    if (!g) return -1;
    const int64_t key = gguf_find_key(g, "tokenizer.chat_template");
    /* (a key of another type is no template: gguf_get_val_str would abort on it) */
    const char * t = (key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_STRING) ? gguf_get_val_str(g, key) : NULL;
    size_t n = t ? strlen(t) : 0;
    if (n > 0x7fffffff) { gguf_free(g); return -1; }
    if (n < (size_t) max_out) { memcpy(out, t ? t : "", n); out[n] = '\0'; }
    gguf_free(g);
    return (int) n;
}

void lmgen_free(void * handle) {
    if (!handle) return;
    lmgen_t * h = (lmgen_t *) handle;
    if (h->smpl) llama_sampler_free(h->smpl);
    llama_free(h->ctx);
    llama_model_free(h->model);
    free(h);
}
