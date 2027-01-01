/* stub_gguf_shim.c — a stand-in for gguf_shim.so (development and CI only; never shipped).
 * The five lmembed_* symbols luamemo/embedders/gguf_ffi.lua declares, with a hashed bag of
 * words instead of llama.cpp: no model, no libllama, and a search still finds what was
 * written, because shared words give similar vectors. 384 dimensions, luamemo's default
 * embed_dim (embed.lua refuses a vector of another size). A text longer than EMBED_CAP bytes is
 * embedded from its start and flagged (lmembed_last_truncated), as a model does past its context.
 * A text holding "@@NAN" gives its first value as the float bits 0xffd00001 ("@@NAN_END": its last), a NaN LuaJIT
 * would read as a table: what llama.cpp gives for a model whose weights are such NaNs (measured with
 * all-MiniLM-L6-v2, 2026-12-11; there every value was one). One value, at either end: a check must read them all.
 *
 * And the lmgen_* symbols luamemo/sensing/generate.lua declares, for a language model that is
 * a text file: the file's text is the model's chat template (an empty file: a model without
 * one), and lmgen_complete answers with the prompt it was given, so a test can read exactly
 * what luamemo sent. A prompt holding "@@SLOW" takes $STUB_SLOW_SECONDS (3) to answer (a long
 * generation), which lmgen_complete2's deadline cuts short. The runtime controls (lmrt_quiet,
 * the thread setters) and the model loads are recorded for lmstub_state to report.
 * Older shims are imitated at build time: -DSTUB_054 is the shim luamemo 0.5.4 shipped (no
 * lmgen_template_of, lmgen_tokens, lmgen_complete2, thread setters or lmrt_quiet), -DSTUB_051 one built before
 * luamemo 0.5.2 (also no lmgen_chat_template).
 *   cc -O2 -fPIC -shared stub_gguf_shim.c -o gguf_shim.so -lm
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DIM 384
/* The stand-in model's "context": a longer text is embedded from its first EMBED_CAP bytes and
 * flagged, as llama.cpp does with a text longer than the model's context. */
#define EMBED_CAP 4000
static int g_last_truncated = 0;

void * lmembed_load(const char * path, int n_ctx, int n_gpu_layers) {
    static int handle;
    (void) path; (void) n_ctx; (void) n_gpu_layers;
    return &handle;
}

int lmembed_dim(void * handle) { return handle ? DIM : -1; }

int lmembed_embed(void * handle, const char * text, float * out, int max_dim) {
    if (!handle || !text || !out || max_dim < DIM) return -1;
    memset(out, 0, sizeof(float) * DIM);
    if (strstr(text, "@@NAN")) {
        const uint32_t nan_bits = 0xffd00001u;
        for (int i = 0; i < DIM; i++) out[i] = 0.05f;
        memcpy(&out[strstr(text, "@@NAN_END") ? DIM - 1 : 0], &nan_bits, sizeof nan_bits);
        return DIM;
    }
    const char * end = text + strlen(text);
    g_last_truncated = (end - text) > EMBED_CAP;
    if (g_last_truncated) end = text + EMBED_CAP;
    uint32_t h = 2166136261u;
    int in_word = 0;
    for (const char * p = text;; p++) {
        if (p < end && isalnum((unsigned char) *p)) {
            h = (h ^ (uint32_t) tolower((unsigned char) *p)) * 16777619u;
            in_word = 1;
        } else {
            if (in_word) out[h % DIM] += 1.0f;
            h = 2166136261u; in_word = 0;
            if (p >= end) break;
        }
    }
    double ss = 0.0;
    for (int i = 0; i < DIM; i++) ss += (double) out[i] * out[i];
    if (ss == 0.0) { out[0] = 1.0f; return DIM; }
    double inv = 1.0 / sqrt(ss);
    for (int i = 0; i < DIM; i++) out[i] = (float) (out[i] * inv);
    return DIM;
}

int lmembed_last_truncated(void * handle) { return handle ? g_last_truncated : 0; }

void lmembed_free(void * handle) { (void) handle; }

/* ---- generation: the model is a text file, its text the chat template ---- */

/* (larger than luamemo's first read of a template, 64 KB: a test can give it a longer one) */
#define TMPL_CAP (1 << 20)
static char g_tmpl[TMPL_CAP];
static int g_gen_loads = 0;   /* lmgen_load calls, for lmstub_state(3): which paths load the model */
static int g_template_reads = 0;   /* lmgen_template_of calls, for lmstub_state(4) */
static int g_gen_ctx = 0;     /* the context lmgen_load was last asked for, for lmstub_state(5) */
static int g_quiet = -1, g_embed_threads = 0, g_gen_threads = 0;   /* what the runtime controls last set */

/* The file's text into buf (NUL-terminated) → its length, or -1 when it can't be read or is too long. */
static int read_text(const char * path, char * buf, int cap) {
    FILE * f = path ? fopen(path, "rb") : NULL;
    if (!f) return -1;
    size_t n = fread(buf, 1, (size_t) cap, f);
    fclose(f);
    if (n >= (size_t) cap) return -1;
    buf[n] = '\0';
    return (int) n;
}

void * lmgen_load(const char * path, int n_ctx, int n_gpu_layers) {
    static int handle;
    (void) n_gpu_layers;
    g_gen_ctx = n_ctx;
    g_gen_loads++;
    return read_text(path, g_tmpl, TMPL_CAP) < 0 ? NULL : &handle;
}

/* How long a "@@SLOW" answer takes: $STUB_SLOW_SECONDS, else 3. */
static double slow_seconds(void) {
    const char * s = getenv("STUB_SLOW_SECONDS");
    double v = s ? atof(s) : 0.0;
    return v > 0 ? v : 3.0;
}

static double now_epoch(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec / 1e9;
}

/* The answer: the prompt itself. A "@@SLOW" prompt takes slow_seconds() and answers SLOW_ANSWER
 * (a summary luamemo accepts), unless the deadline (> 0) comes first — then *stopped = 1 and
 * the answer is a fragment ("PARTIAL"). */
#define SLOW_ANSWER "{\"title\": \"Slow\", \"body\": \"A summary that took long to write.\"}"
static int answer(const char * prompt, char * out, int max_out, double deadline, int * stopped) {
    if (stopped) *stopped = 0;
    if (!prompt || !out || max_out < 1) return -1;
    const char * text = prompt;
    if (strstr(prompt, "@@SLOW")) {
        text = SLOW_ANSWER;
        double end = now_epoch() + slow_seconds();
        struct timespec tick = { 0, 10 * 1000 * 1000 };
        while (now_epoch() < end) {
            if (deadline > 0 && now_epoch() >= deadline) { if (stopped) *stopped = 1; text = "PARTIAL"; break; }
            nanosleep(&tick, NULL);
        }
    }
    size_t n = strlen(text);
    if (n > (size_t) max_out - 1) n = (size_t) max_out - 1;
    memcpy(out, text, n);
    out[n] = '\0';
    return (int) n;
}

int lmgen_complete(void * handle, const char * prompt, char * out, int max_out, int max_tokens) {
    (void) max_tokens;
    if (!handle) return -1;
    return answer(prompt, out, max_out, 0.0, NULL);
}

void lmgen_free(void * handle) { (void) handle; }

#ifndef STUB_051
const char * lmgen_chat_template(void * handle) { return handle && g_tmpl[0] ? g_tmpl : NULL; }

#ifndef STUB_054
int lmgen_template_of(const char * path, char * out, int max_out) {
    static char buf[TMPL_CAP];
    g_template_reads++;
    if (!out || max_out < 1) return -1;
    int n = read_text(path, buf, TMPL_CAP);
    if (n < 0) return -1;
    if (n < max_out) memcpy(out, buf, (size_t) n + 1);
    return n;
}

/* (a token of this model is $STUB_TOKEN_BYTES bytes, else 4, and its context what lmgen_load was asked for) */
int lmgen_tokens(void * handle, const char * prompt, int * most) {
    if (!handle || !prompt) return -1;
    const char * s = getenv("STUB_TOKEN_BYTES");
    int per = s ? atoi(s) : 0;
    if (per < 1) per = 4;
    if (most) *most = g_gen_ctx;
    return ((int) strlen(prompt) + per - 1) / per;
}

int lmgen_complete2(void * handle, const char * prompt, char * out, int max_out, int max_tokens,
                    double deadline_epoch, int * stopped) {
    (void) max_tokens;
    if (stopped) *stopped = 0;
    if (!handle) return -1;
    return answer(prompt, out, max_out, deadline_epoch, stopped);
}

/* The runtime controls, recorded: what was last set, for lmstub_state — and, for a test that
 * reads another process (memo maintain), one line per call appended to $STUB_STATE_FILE. */
static void note(const char * what, int n) {
    const char * path = getenv("STUB_STATE_FILE");
    FILE * f = (path && *path) ? fopen(path, "a") : NULL;
    if (f) { fprintf(f, "%s=%d\n", what, n); fclose(f); }
}
void lmrt_quiet(int on) { g_quiet = on; note("quiet", on); }
void lmembed_set_threads(void * handle, int n, int n_batch) {
    (void) n_batch;
    if (handle) { g_embed_threads = n; note("embed_threads", n); }
}
void lmgen_set_threads(void * handle, int n, int n_batch) {
    (void) n_batch;
    if (handle) { g_gen_threads = n; note("gen_threads", n); }
}

#endif
#endif

/* Stand-in only, in every variant: 0 → lmrt_quiet's last argument (-1: never called), 1 → the embedder's
 * threads, 2 → the generator's (0: never set), 3 → how many times lmgen_load ran, 4 → lmgen_template_of, 5 → the
 * context lmgen_load was last asked for. */
int lmstub_state(int what) {
    return what == 0 ? g_quiet : what == 1 ? g_embed_threads : what == 2 ? g_gen_threads
         : what == 3 ? g_gen_loads : what == 4 ? g_template_reads : g_gen_ctx;
}
