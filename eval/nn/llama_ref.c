/* llama_ref: llama.cpp as a reference for the own engine (plan Phase 6.1). Dev and CI only, never shipped.
 *
 * It links libllama like gguf/build.sh does and shows what the GGUF shim cannot: token ids, the logits of every
 * step, the embedding of a text, and generation speed apart from the prompt's. Built by eval/nn/llama_ref.sh
 * against a llama.cpp checkout (eval/release/source_build.sh --llama-only builds one at the pinned tag).
 *
 *   llama_ref tokenize MODEL TEXTS [--add 0|1] [--special 0|1]
 *       TEXTS holds texts separated by NUL bytes (a file with no NUL is one text). One line per text on stdout:
 *       its ids, separated by spaces. --add: add BOS/EOS as the vocabulary says (default 1); --special: parse
 *       control tokens written in the text (default 1, as lmgen_complete2 does; lmembed_embed uses 0).
 *       Loads the vocabulary only (vocab_only), so a GGUF holding only tokenizer keys is enough (plan 6.4).
 *   llama_ref vocab MODEL
 *       One line per token: id, llama_vocab_get_attr (llama.cpp's attributes after its own fix-ups), 1 if
 *       llama_vocab_is_eog (generation stops there) else 0, and the piece
 *       llama_token_to_piece gives with special 1 and with special 0, each as hex ("-" when empty). Vocab only.
 *   llama_ref logits MODEL IDS OUT [--mode batch|step]
 *       IDS: token ids separated by white space. Writes the logits after every position into OUT (format below).
 *       batch: the whole sequence in one llama_decode (as a prompt is computed); step: one token per call (as
 *       generation is computed). Prints "rows cols" on stdout.
 *   llama_ref generate MODEL PROMPT N [--logits OUT] [--ids OUT]
 *       lmgen_complete2's path exactly: tokenize with add + special, one llama_decode for the prompt, then greedy
 *       (llama_sampler_init_greedy) until an end-of-generation token or N tokens. The text on stdout. On stderr:
 *       the prompt's tokens and time, and the generated tokens and time, each with its tokens a second.
 *       --logits: the distribution each generated token was taken from (OUT format below); --ids: the prompt's
 *       and the generated ids, one line each.
 *   llama_ref embed MODEL TEXTS OUT
 *       lmembed_embed's path exactly: MEAN pooling, tokenize with add and no special, the first n_ctx tokens,
 *       L2-normalised. One row per text in OUT. Prints "rows cols" on stdout.
 *   llama_ref embed-ids MODEL IDS OUT
 *       embed's computation on ids given (plan 6.7: luamemo's BERT tokenizer is Hugging Face's, not llama.cpp's):
 *       IDS holds one text per line, its ids separated by spaces, used as they are (no BOS/EOS added, none cut).
 *   llama_ref gen-speed MODEL IDS N
 *   llama_ref embed-speed MODEL IDS
 *       The G-SPEED runs (plan 7.9, eval/nn/speed_bench.lua; eval/nn/speed_run.lua is the own engine's twin, with
 *       the same arguments and the same lines). gen-speed: IDS is the prompt as ids; the prompt in one llama_decode
 *       (logits of its last token), then N greedy steps (the first largest logit, the token decoded), never stopping
 *       early. embed-speed: IDS as embed-ids reads it, each text embedded as embed-ids does, no file written. Before
 *       the timer each computes once and clears (one token of the prompt; the first text), as the own engine does.
 *       stdout, one value a line: "@@ <label> <number>" — gen-speed: prompt_tokens, prompt_ms, prompt_cpu_ms,
 *       step_tokens, step_ms, step_cpu_ms; embed-speed: texts, embed_ms, embed_cpu_ms; both rss_kb (the process's
 *       peak) — and "@@digest <16 hex>": FNV-1a 64 over the bytes, little-endian, of what was computed (gen-speed:
 *       the N ids as int32, then the logits after the last step as float32; embed-speed: every vector's float32s).
 *       CPU is the process's user + system time (every thread) over the timed part, from getrusage.
 *
 * logits --mode step also takes --dump DIR [--dump-steps N]: every F32 result of the first N steps, see dump_cb;
 * embed-ids takes it too, a "step" being a text.
 *
 * Common options: --threads N (generation and batch; default 4), --ctx N (default 4096 for logits and generate,
 * the shim's; for embed the trained context up to 8192, as the shim does), --kv f16|f32|q8_0 (the KV cache's kind:
 * K and V F16, llama.cpp's and the shim's default; both F32; or K Q8_0 and V F16, llama.cpp's --cache-type-k q8_0),
 * --fa auto|on|off (flash attention; default auto, as the shim).
 *
 * OUT format: "LREF" magic, uint32 version (1), uint32 rows, uint32 cols, then rows * cols little-endian float32.
 *
 * Exit: 0 ok, 1 a failure (named on stderr), 2 a usage error. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE   /* (struct rusage's ru_maxrss: macOS hides it under a plain _POSIX_C_SOURCE) */
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/resource.h>
#include "llama.h"

static int g_threads = 4, g_ctx = 0;
static enum ggml_type g_kv_k = GGML_TYPE_F16, g_kv_v = GGML_TYPE_F16;
static enum llama_flash_attn_type g_fa = LLAMA_FLASH_ATTN_TYPE_AUTO;

/* --dump DIR (logits --mode step only; plan 6.7: find the first op where the engine differs): every contiguous F32
 * result of the first --dump-steps steps (default 1) is written to DIR/s<step>-<seq>.f32 as raw floats (seq: the
 * result's number within its step), and a line "step seq op ne0 ne1 ne2 ne3 name" to DIR/index.txt. The callback
 * makes the scheduler compute node by node; the logits written are still the run's (compare them with an undumped
 * run to see that nothing changed). */
static void die(const char * what);
static const char * g_dump = NULL;
static int g_dump_steps = 1, g_dump_step = 0;
static FILE * g_dump_index = NULL;

static bool dump_cb(struct ggml_tensor * t, bool ask, void * ud) {
    (void) ud;
    if (!g_dump || g_dump_step >= g_dump_steps) return ask ? false : true;
    if (ask) return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    size_t n = (size_t) ggml_nelements(t);
    float * buf = (float *) malloc(n * sizeof(float) + 1);
    if (!buf) die("out of memory");
    ggml_backend_tensor_get(t, buf, 0, n * sizeof(float));
    static int seq = 0, seq_step = -1;
    if (seq_step != g_dump_step) { seq = 0; seq_step = g_dump_step; }
    char path[4096];
    snprintf(path, sizeof path, "%s/s%d-%04d.f32", g_dump, g_dump_step, seq);
    FILE * f = fopen(path, "wb");
    if (!f) die("cannot write a dump file");
    if (fwrite(buf, sizeof(float), n, f) != n) die("short dump write");
    fclose(f);
    free(buf);
    /* index: step seq op ne0 ne1 ne2 ne3 name (the name last: it may hold spaces) */
    fprintf(g_dump_index, "%d %d %s %lld %lld %lld %lld %s\n", g_dump_step, seq, ggml_op_desc(t), (long long) t->ne[0],
            (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->name);
    seq++;
    return true;
}

static void die(const char * what) { fprintf(stderr, "llama_ref: %s\n", what); exit(1); }
static void usage(void) {
    fprintf(stderr, "usage: llama_ref tokenize|vocab|logits|generate|embed|embed-ids|gen-speed|embed-speed MODEL ..."
                    " (see the header of llama_ref.c)\n");
    exit(2);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

/* The process's user + system CPU time in ms (every thread), and its peak resident set in KB (macOS counts bytes). */
static double cpu_ms(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) die("getrusage failed");
    return ((double) ru.ru_utime.tv_sec + (double) ru.ru_stime.tv_sec) * 1e3
         + ((double) ru.ru_utime.tv_usec + (double) ru.ru_stime.tv_usec) * 1e-3;
}
static long rss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) die("getrusage failed");
#ifdef __APPLE__
    return (long) (ru.ru_maxrss / 1024);
#else
    return (long) ru.ru_maxrss;
#endif
}

/* FNV-1a 64 over a 32-bit value's four bytes, little-endian (the digest of the speed runs; speed_run.lua's twin). */
#define FNV_START 0xcbf29ce484222325ULL
static uint64_t fnv_u32(uint64_t h, uint32_t v) {
    for (int i = 0; i < 4; i++) { h ^= (v >> (8 * i)) & 0xffu; h *= 0x100000001b3ULL; }
    return h;
}
static uint64_t fnv_floats(uint64_t h, const float * x, size_t n) {
    for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); h = fnv_u32(h, u); }
    return h;
}

static void quiet(enum ggml_log_level level, const char * text, void * data) {
    (void) data;
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

/* The whole file, NUL-terminated; *len gets its size without the terminator. */
static char * slurp(const char * path, size_t * len) {
    FILE * f = fopen(path, "rb");
    if (!f) die("cannot open an input file");
    if (fseek(f, 0, SEEK_END) != 0) die("cannot size an input file");
    long n = ftell(f);
    if (n < 0) die("cannot size an input file");
    rewind(f);
    char * buf = (char *) malloc((size_t) n + 1);
    if (!buf) die("out of memory");
    if (n > 0 && fread(buf, 1, (size_t) n, f) != (size_t) n) die("short read");
    fclose(f);
    buf[n] = '\0';
    *len = (size_t) n;
    return buf;
}

static struct llama_model * load_model(const char * path, int vocab_only) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = vocab_only != 0;
    struct llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) die("cannot load the model");
    return m;
}

static struct llama_context * make_ctx(struct llama_model * m, int n_ctx, int embeddings) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = cp.n_ctx;
    if (embeddings) {
        cp.embeddings = true;
        cp.n_ubatch = cp.n_ctx;
        cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    }
    cp.n_threads = g_threads;
    cp.n_threads_batch = g_threads;
    cp.flash_attn_type = g_fa;
    cp.type_k = g_kv_k;
    cp.type_v = g_kv_v;
    if (g_dump) { cp.cb_eval = dump_cb; cp.cb_eval_user_data = NULL; }
    struct llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) die("cannot make a context");
    return ctx;
}

/* Tokenize `text` (len bytes); returns the count, *out an allocated array. */
static int32_t tokenize(const struct llama_vocab * v, const char * text, int32_t len, int add, int special,
                        llama_token ** out) {
    int32_t need = -llama_tokenize(v, text, len, NULL, 0, add != 0, special != 0);
    if (need < 0) die("tokenize failed");
    llama_token * t = (llama_token *) malloc(sizeof(llama_token) * (size_t) (need > 0 ? need : 1));
    if (!t) die("out of memory");
    int32_t n = need > 0 ? llama_tokenize(v, text, len, t, need, add != 0, special != 0) : 0;
    if (n < 0) die("tokenize failed");
    *out = t;
    return n;
}

static FILE * open_out(const char * path, uint32_t rows, uint32_t cols) {
    FILE * f = fopen(path, "wb");
    if (!f) die("cannot write an output file");
    uint32_t hdr[3] = { 1u, rows, cols };
    if (fwrite("LREF", 1, 4, f) != 4 || fwrite(hdr, sizeof hdr, 1, f) != 1) die("write failed");
    return f;
}

static void put_row(FILE * f, const float * row, int32_t cols) {
    if (fwrite(row, sizeof(float), (size_t) cols, f) != (size_t) cols) die("write failed");
}

/* The rows count is known only at the end in generate: rewrite it. */
static void close_out(FILE * f, uint32_t rows) {
    if (fseek(f, 8, SEEK_SET) != 0 || fwrite(&rows, sizeof rows, 1, f) != 1 || fclose(f) != 0) die("write failed");
}

/* TEXTS (texts separated by NUL bytes; a trailing NUL ends the list, an empty file is one empty text): the text at
 * *at, its length in *n, *at moved past it; NULL after the last. */
static const char * next_text(const char * buf, size_t len, size_t * at, int32_t * n) {
    const size_t start = *at;
    if (start > len || (start == len && len > 0 && buf[len - 1] == '\0')) return NULL;
    size_t i = start;
    while (i < len && buf[i] != '\0') i++;
    *n = (int32_t) (i - start);
    *at = i + 1;
    return buf + start;
}

static int cmd_tokenize(struct llama_model * m, const char * path, int add, int special) {
    const struct llama_vocab * v = llama_model_get_vocab(m);
    size_t len, at = 0;
    char * buf = slurp(path, &len);
    const char * text;
    int32_t text_len;
    while ((text = next_text(buf, len, &at, &text_len))) {
        llama_token * t;
        int32_t n = tokenize(v, text, text_len, add, special, &t);
        for (int32_t k = 0; k < n; k++) printf(k ? " %d" : "%d", t[k]);
        putchar('\n');
        free(t);
    }
    free(buf);
    return 0;
}

static void put_hex(const char * s, int32_t n) {
    if (n <= 0) { fputs("-", stdout); return; }
    for (int32_t i = 0; i < n; i++) printf("%02x", (unsigned char) s[i]);
}

static int cmd_vocab(struct llama_model * m) {
    const struct llama_vocab * v = llama_model_get_vocab(m);
    int32_t n = llama_vocab_n_tokens(v);
    int32_t cap = 256;
    char * buf = (char *) malloc((size_t) cap);
    if (!buf) die("out of memory");
    for (int32_t id = 0; id < n; id++) {
        printf("%d %d %d ", id, (int) llama_vocab_get_attr(v, id), llama_vocab_is_eog(v, id) ? 1 : 0);
        for (int sp = 1; sp >= 0; sp--) {
            int32_t k = llama_token_to_piece(v, id, buf, cap, 0, sp != 0);
            if (k < 0) {
                cap = -k;
                buf = (char *) realloc(buf, (size_t) cap);
                if (!buf) die("out of memory");
                k = llama_token_to_piece(v, id, buf, cap, 0, sp != 0);
                if (k < 0) die("token_to_piece failed");
            }
            put_hex(buf, k);
            putchar(sp ? ' ' : '\n');
        }
    }
    free(buf);
    return 0;
}

/* IDS: at least one id, each below nv (the vocabulary's size). */
static int32_t read_ids(const char * path, int32_t nv, llama_token ** out) {
    size_t len;
    char * buf = slurp(path, &len);
    int32_t cap = 1024, n = 0;
    llama_token * t = (llama_token *) malloc(sizeof(llama_token) * (size_t) cap);
    if (!t) die("out of memory");
    char * p = buf;
    for (;;) {
        char * end;
        long id = strtol(p, &end, 10);
        if (end == p) break;
        if (id < 0 || id >= nv) die("an id beyond the vocabulary");
        if (n == cap) {
            cap *= 2;
            t = (llama_token *) realloc(t, sizeof(llama_token) * (size_t) cap);
            if (!t) die("out of memory");
        }
        t[n++] = (llama_token) id;
        p = end;
    }
    while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') p++;
    if (*p != '\0') die("IDS holds something that is not an id");
    if (n == 0) die("IDS is empty");
    free(buf);
    *out = t;
    return n;
}

/* n ids as one sequence from position 0, every row an output. The caller frees it (llama_batch_free). */
static struct llama_batch one_seq_batch(const llama_token * ids, int32_t n) {
    struct llama_batch b = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; i++) {
        b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
    }
    b.n_tokens = n;
    return b;
}

/* --dump's index.txt, when --dump was given */
static void open_dump_index(void) {
    if (!g_dump) return;
    char path[4096];
    snprintf(path, sizeof path, "%s/index.txt", g_dump);
    g_dump_index = fopen(path, "w");
    if (!g_dump_index) die("cannot write the dump index");
}

static int cmd_logits(struct llama_model * m, const char * ids_path, const char * out_path, int step) {
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_token * ids;
    int32_t n = read_ids(ids_path, nv, &ids);
    int n_ctx = g_ctx > 0 ? g_ctx : 4096;
    if (n > n_ctx) die("more ids than --ctx");
    struct llama_context * ctx = make_ctx(m, n_ctx, 0);
    FILE * f = open_out(out_path, (uint32_t) n, (uint32_t) nv);
    if (step) {
        open_dump_index();
        for (int32_t i = 0; i < n; i++) {
            g_dump_step = i;
            if (llama_decode(ctx, llama_batch_get_one(&ids[i], 1)) != 0) die("decode failed");
            put_row(f, llama_get_logits_ith(ctx, -1), nv);
        }
        if (g_dump_index) fclose(g_dump_index);
    } else if (g_dump) {
        die("--dump needs --mode step");
    } else {
        struct llama_batch b = one_seq_batch(ids, n);
        if (llama_decode(ctx, b) != 0) die("decode failed");
        for (int32_t i = 0; i < n; i++) put_row(f, llama_get_logits_ith(ctx, i), nv);
        llama_batch_free(b);
    }
    close_out(f, (uint32_t) n);
    printf("%d %d\n", n, nv);
    llama_free(ctx);
    free(ids);
    return 0;
}

static int cmd_generate(struct llama_model * m, const char * prompt_path, int max_new, const char * logits_path,
                        const char * ids_path) {
    size_t len;
    char * prompt = slurp(prompt_path, &len);
    const struct llama_vocab * v = llama_model_get_vocab(m);
    const int32_t nv = llama_vocab_n_tokens(v);
    struct llama_context * ctx = make_ctx(m, g_ctx > 0 ? g_ctx : 4096, 0);
    struct llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    llama_token * toks;
    int32_t np = tokenize(v, prompt, (int32_t) len, 1, 1, &toks);
    if (np <= 0) die("the prompt has no tokens");
    if (np >= (int32_t) llama_n_ctx(ctx)) die("the prompt does not fit --ctx");
    FILE * lf = logits_path ? open_out(logits_path, 0, (uint32_t) nv) : NULL;
    llama_token * gen = (llama_token *) malloc(sizeof(llama_token) * (size_t) (max_new > 0 ? max_new : 1));
    if (!gen) die("out of memory");

    double t0 = now_s();
    if (llama_decode(ctx, llama_batch_get_one(toks, np)) != 0) die("decode failed");
    double t1 = now_s();
    int32_t ng = 0;
    while (ng < max_new && np + ng < (int32_t) llama_n_ctx(ctx)) {
        if (lf) put_row(lf, llama_get_logits_ith(ctx, -1), nv);
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        gen[ng++] = tok;
        if (llama_vocab_is_eog(v, tok)) break;
        char piece[512];
        int32_t pn = llama_token_to_piece(v, tok, piece, (int32_t) sizeof piece, 0, false);
        if (pn > 0) fwrite(piece, 1, (size_t) pn, stdout);
        if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) die("decode failed");
    }
    double t2 = now_s();
    fflush(stdout);
    if (lf) close_out(lf, (uint32_t) ng);
    /* A final end-of-generation token is sampled but not computed: count only the decoded ones. */
    int32_t decoded = (ng > 0 && llama_vocab_is_eog(v, gen[ng - 1])) ? ng - 1 : ng;
    fprintf(stderr, "prompt %d tokens %.1f ms %.1f tok/s; generated %d tokens %.1f ms %.1f tok/s; threads %d\n",
            np, (t1 - t0) * 1e3, np / (t1 - t0), decoded, (t2 - t1) * 1e3,
            decoded > 0 ? decoded / (t2 - t1) : 0.0, g_threads);
    if (ids_path) {
        FILE * f = fopen(ids_path, "w");
        if (!f) die("cannot write an output file");
        for (int32_t i = 0; i < np; i++) fprintf(f, i ? " %d" : "%d", toks[i]);
        fputc('\n', f);
        for (int32_t i = 0; i < ng; i++) fprintf(f, i ? " %d" : "%d", gen[i]);
        fputc('\n', f);
        if (fclose(f) != 0) die("write failed");
    }
    llama_sampler_free(smpl);
    llama_free(ctx);
    free(toks); free(gen); free(prompt);
    return 0;
}

/* The first largest of n logits (llama.cpp's greedy sampler takes the first of equal ones too). */
static llama_token argmax(const float * x, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return (llama_token) best;
}

static int cmd_gen_speed(struct llama_model * m, const char * ids_path, int n_new) {
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_token * ids;
    int32_t np = read_ids(ids_path, nv, &ids);
    int n_ctx = g_ctx > 0 ? g_ctx : 4096;
    if (np + n_new > n_ctx) die("the prompt and N steps do not fit --ctx");
    struct llama_context * ctx = make_ctx(m, n_ctx, 0);
    llama_token * gen = (llama_token *) malloc(sizeof(llama_token) * (size_t) n_new);
    if (!gen) die("out of memory");
    /* computed once before the timer, then cleared: one token of the prompt */
    if (llama_decode(ctx, llama_batch_get_one(ids, 1)) != 0) die("decode failed");
    llama_memory_clear(llama_get_memory(ctx), true);

    double c0 = cpu_ms(), t0 = now_s();
    if (llama_decode(ctx, llama_batch_get_one(ids, np)) != 0) die("decode failed");
    double t1 = now_s(), c1 = cpu_ms();
    const float * logits = llama_get_logits_ith(ctx, -1);
    for (int32_t i = 0; i < n_new; i++) {
        gen[i] = argmax(logits, nv);
        if (llama_decode(ctx, llama_batch_get_one(&gen[i], 1)) != 0) die("decode failed");
        logits = llama_get_logits_ith(ctx, -1);
    }
    double t2 = now_s(), c2 = cpu_ms();

    uint64_t h = FNV_START;
    for (int32_t i = 0; i < n_new; i++) h = fnv_u32(h, (uint32_t) gen[i]);
    h = fnv_floats(h, logits, (size_t) nv);
    printf("@@ prompt_tokens %d\n@@ prompt_ms %.3f\n@@ prompt_cpu_ms %.3f\n", np, (t1 - t0) * 1e3, c1 - c0);
    printf("@@ step_tokens %d\n@@ step_ms %.3f\n@@ step_cpu_ms %.3f\n", n_new, (t2 - t1) * 1e3, c2 - c1);
    printf("@@ rss_kb %ld\n@@digest %016llx\n", rss_kb(), (unsigned long long) h);
    llama_free(ctx);
    free(ids); free(gen);
    return 0;
}

static int embed_n_ctx(struct llama_model * m) {
    if (g_ctx > 0) return g_ctx;
    int32_t trained = llama_model_n_ctx_train(m);
    return (trained > 0 && trained < 8192) ? trained : 8192;
}

static int32_t embed_dim(struct llama_model * m) {
    int32_t dim = llama_model_n_embd_out(m);
    return dim > 0 ? dim : llama_model_n_embd(m);
}

/* One text's ids through the encoder, MEAN pooled, L2-normalised into row. */
static void embed_one(struct llama_model * m, struct llama_context * ctx, const llama_token * t, int32_t n,
                      float * row, int32_t dim) {
    struct llama_batch b = one_seq_batch(t, n);
    int32_t rc = (llama_model_has_encoder(m) || llama_get_memory(ctx) == NULL)
        ? llama_encode(ctx, b) : llama_decode(ctx, b);
    if (rc != 0) die("encode failed");
    const float * e = llama_get_embeddings_seq(ctx, 0);
    if (!e) e = llama_get_embeddings(ctx);
    if (!e) die("no embedding");
    double ss = 0.0;
    for (int32_t k = 0; k < dim; k++) ss += (double) e[k] * (double) e[k];
    double inv = ss > 0.0 ? 1.0 / sqrt(ss) : 1.0;
    for (int32_t k = 0; k < dim; k++) row[k] = (float) (e[k] * inv);
    llama_batch_free(b);
    if (llama_get_memory(ctx)) llama_memory_clear(llama_get_memory(ctx), true);
}

static int cmd_embed(struct llama_model * m, const char * texts_path, const char * out_path) {
    int n_ctx = embed_n_ctx(m);
    struct llama_context * ctx = make_ctx(m, n_ctx, 1);
    const struct llama_vocab * v = llama_model_get_vocab(m);
    int32_t dim = embed_dim(m);
    size_t len, at = 0;
    char * buf = slurp(texts_path, &len);
    FILE * f = open_out(out_path, 0, (uint32_t) dim);
    float * row = (float *) malloc(sizeof(float) * (size_t) dim);
    if (!row) die("out of memory");
    uint32_t rows = 0;
    const char * text;
    int32_t text_len;
    while ((text = next_text(buf, len, &at, &text_len))) {
        llama_token * t;
        int32_t n = tokenize(v, text, text_len, 1, 0, &t);
        if (n <= 0) die("a text has no tokens");
        if (n > n_ctx) n = n_ctx;
        embed_one(m, ctx, t, n, row, dim);
        put_row(f, row, dim);
        rows++;
        free(t);
    }
    close_out(f, rows);
    printf("%u %d\n", rows, dim);
    free(row); free(buf);
    llama_free(ctx);
    return 0;
}

/* IDS as embed-ids reads it (one text a line, its ids separated by spaces) → the texts, each ending where the next
 * begins: ids[off[k] .. off[k + 1]) is text k. Returns the count of texts. */
static int32_t read_texts(const char * ids_path, int32_t nv, int n_ctx, llama_token ** ids_out, int32_t ** off_out) {
    size_t len;
    char * buf = slurp(ids_path, &len);
    llama_token * ids = (llama_token *) malloc(sizeof(llama_token) * (len / 2 + 1));
    int32_t * off = (int32_t *) malloc(sizeof(int32_t) * (len / 2 + 2));
    if (!ids || !off) die("out of memory");
    int32_t rows = 0, total = 0;
    off[0] = 0;
    char * p = buf;
    while (*p) {
        char * eol = strchr(p, '\n');
        if (eol) *eol = '\0';
        int32_t n = 0;
        char * q = p;
        for (;;) {
            char * end;
            long id = strtol(q, &end, 10);
            if (end == q) break;
            if (id < 0 || id >= nv) die("an id beyond the vocabulary");
            if (n == n_ctx) die("a line holds more ids than the context");
            ids[total + n++] = (llama_token) id;
            q = end;
        }
        while (*q == ' ' || *q == '\t' || *q == '\r') q++;
        if (*q != '\0') die("IDS holds something that is not an id");
        if (n == 0) die("a line holds no ids");
        total += n;
        off[++rows] = total;
        if (!eol) break;
        p = eol + 1;
    }
    free(buf);
    *ids_out = ids; *off_out = off;
    return rows;
}

static int cmd_embed_ids(struct llama_model * m, const char * ids_path, const char * out_path) {
    int n_ctx = embed_n_ctx(m);
    const struct llama_vocab * v = llama_model_get_vocab(m);
    const int32_t nv = llama_vocab_n_tokens(v);
    int32_t dim = embed_dim(m);
    llama_token * ids; int32_t * off;
    int32_t texts = read_texts(ids_path, nv, n_ctx, &ids, &off);
    open_dump_index();
    struct llama_context * ctx = make_ctx(m, n_ctx, 1);
    FILE * f = open_out(out_path, 0, (uint32_t) dim);
    float * row = (float *) malloc(sizeof(float) * (size_t) dim);
    if (!row) die("out of memory");
    for (int32_t k = 0; k < texts; k++) {
        g_dump_step = (int) k;
        embed_one(m, ctx, ids + off[k], off[k + 1] - off[k], row, dim);
        put_row(f, row, dim);
    }
    if (g_dump_index) fclose(g_dump_index);
    close_out(f, (uint32_t) texts);
    printf("%d %d\n", texts, dim);
    free(row); free(ids); free(off);
    llama_free(ctx);
    return 0;
}

static int cmd_embed_speed(struct llama_model * m, const char * ids_path) {
    int n_ctx = embed_n_ctx(m);
    const struct llama_vocab * v = llama_model_get_vocab(m);
    const int32_t nv = llama_vocab_n_tokens(v);
    int32_t dim = embed_dim(m);
    llama_token * ids; int32_t * off;
    int32_t texts = read_texts(ids_path, nv, n_ctx, &ids, &off);
    if (texts == 0) die("IDS is empty");
    struct llama_context * ctx = make_ctx(m, n_ctx, 1);
    float * rows = (float *) malloc(sizeof(float) * (size_t) dim * (size_t) texts);
    if (!rows) die("out of memory");
    embed_one(m, ctx, ids, off[1], rows, dim);   /* computed once before the timer: the first text */

    double c0 = cpu_ms(), t0 = now_s();
    for (int32_t k = 0; k < texts; k++) embed_one(m, ctx, ids + off[k], off[k + 1] - off[k], rows + (size_t) k * dim, dim);
    double t1 = now_s(), c1 = cpu_ms();

    uint64_t h = fnv_floats(FNV_START, rows, (size_t) dim * (size_t) texts);
    printf("@@ texts %d\n@@ embed_ms %.3f\n@@ embed_cpu_ms %.3f\n", texts, (t1 - t0) * 1e3, c1 - c0);
    printf("@@ rss_kb %ld\n@@digest %016llx\n", rss_kb(), (unsigned long long) h);
    free(rows); free(ids); free(off);
    llama_free(ctx);
    return 0;
}

enum cmd { CMD_TOKENIZE, CMD_VOCAB, CMD_LOGITS, CMD_GENERATE, CMD_EMBED, CMD_EMBED_IDS, CMD_GEN_SPEED, CMD_EMBED_SPEED };
/* each command's name, its positional arguments (the name included), the vocabulary alone loaded, --dump taken */
static const struct { const char * name; enum cmd cmd; int npos, vocab_only, dumps; } COMMANDS[] = {
    { "tokenize", CMD_TOKENIZE, 3, 1, 0 },   { "vocab", CMD_VOCAB, 2, 1, 0 },
    { "logits", CMD_LOGITS, 4, 0, 1 },       { "generate", CMD_GENERATE, 4, 0, 0 },
    { "embed", CMD_EMBED, 4, 0, 0 },         { "embed-ids", CMD_EMBED_IDS, 4, 0, 1 },
    { "gen-speed", CMD_GEN_SPEED, 4, 0, 0 }, { "embed-speed", CMD_EMBED_SPEED, 3, 0, 0 },
};

int main(int argc, char ** argv) {
    /* Options first, anywhere; the rest are positional. */
    const char * pos[8]; int npos = 0;
    const char * opt_logits = NULL, * opt_ids = NULL, * opt_mode = "batch";
    int add = 1, special = 1;
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        if (a[0] == '-' && a[1] == '-') {
            if (i + 1 >= argc) usage();
            const char * val = argv[++i];
            if (!strcmp(a, "--threads")) g_threads = atoi(val);
            else if (!strcmp(a, "--ctx")) g_ctx = atoi(val);
            else if (!strcmp(a, "--kv")) {
                if (!strcmp(val, "f32")) g_kv_k = g_kv_v = GGML_TYPE_F32;
                else if (!strcmp(val, "q8_0")) g_kv_k = GGML_TYPE_Q8_0;
                else if (strcmp(val, "f16")) usage();
            } else if (!strcmp(a, "--fa")) {
                if (!strcmp(val, "on")) g_fa = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                else if (!strcmp(val, "off")) g_fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                else if (strcmp(val, "auto")) usage();
            }
            else if (!strcmp(a, "--add")) add = atoi(val);
            else if (!strcmp(a, "--special")) special = atoi(val);
            else if (!strcmp(a, "--logits")) opt_logits = val;
            else if (!strcmp(a, "--ids")) opt_ids = val;
            else if (!strcmp(a, "--mode")) opt_mode = val;
            else if (!strcmp(a, "--dump")) g_dump = val;
            else if (!strcmp(a, "--dump-steps")) g_dump_steps = atoi(val);
            else usage();
        } else {
            if (npos == 8) usage();
            pos[npos++] = a;
        }
    }
    if (npos < 2 || g_threads < 1 || g_ctx < 0) usage();
    /* The command and its arguments are checked before the model is loaded. */
    const size_t n_cmds = sizeof COMMANDS / sizeof COMMANDS[0];
    size_t c = 0;
    while (c < n_cmds && strcmp(COMMANDS[c].name, pos[0])) c++;
    if (c == n_cmds || npos != COMMANDS[c].npos || (g_dump && !COMMANDS[c].dumps)) usage();
    const enum cmd cmd = COMMANDS[c].cmd;
    const int step = !strcmp(opt_mode, "step");
    if (cmd == CMD_LOGITS && !step && strcmp(opt_mode, "batch")) usage();
    const int n_new = cmd == CMD_GENERATE || cmd == CMD_GEN_SPEED ? atoi(pos[3]) : 1;
    if (n_new < 1) usage();

    struct llama_model * m = load_model(pos[1], COMMANDS[c].vocab_only);
    int rc = 1;
    switch (cmd) {   /* (no default: -Wall names a command left out) */
    case CMD_TOKENIZE:    rc = cmd_tokenize(m, pos[2], add, special); break;
    case CMD_VOCAB:       rc = cmd_vocab(m); break;
    case CMD_LOGITS:      rc = cmd_logits(m, pos[2], pos[3], step); break;
    case CMD_GENERATE:    rc = cmd_generate(m, pos[2], n_new, opt_logits, opt_ids); break;
    case CMD_EMBED:       rc = cmd_embed(m, pos[2], pos[3]); break;
    case CMD_EMBED_IDS:   rc = cmd_embed_ids(m, pos[2], pos[3]); break;
    case CMD_GEN_SPEED:   rc = cmd_gen_speed(m, pos[2], n_new); break;
    case CMD_EMBED_SPEED: rc = cmd_embed_speed(m, pos[2]); break;
    }
    llama_model_free(m);
    llama_backend_free();
    return rc;
}
