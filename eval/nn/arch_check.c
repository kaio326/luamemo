/* eval/nn/arch_check.c — every kernel nnkern.h exports, on seeded inputs, at 1 and 3 threads (plan 7.7). Dev only;
 * eval/nn/arch_check.sh builds it with nnkern/nnkern.c (-DNN_STATIC) for x86-64 and arm64 and compares the outputs.
 *
 * One line per kernel and shape, "<name> <shape> <FNV-1a 64 of the output bytes>": two builds give the same bits iff
 * their lines are equal (plan D17: every build computing exactly gives x86-64 AVX-512 ggml's bits, which
 * eval/nn/kern_check.sh checks on x86-64). A line ends in " fast" where a build with a fast path (plan 7.14, arm64) may
 * give other bits; which rows of a case those are is written here once (linear_fast, attn_fast), for every build.
 * Checked here, exit 1: the 1- and 3-thread outputs are the same (THREADS-DIFFER), no NaN but luamemo's one leaves a
 * kernel (RAW-NAN), NaNs planted in the weights, the input and the cache reach what they must and nothing else
 * (NAN-ROWS, NAN-CACHE), and on a fast path a row longer than a step's kernel takes has the batch's bits (LONG-ROW).
 *   arch_check            the kernels (conversions, special values through the row conversions, dequantisations,
 *                         every linear type at 1–40 rows, those with a fast path at 70 rows of 267 outputs (272 repacked)
 *                         and at one row longer than a step's kernel takes, the graph ops, delta.h's, codes.h's whole-number
 *                         kernels, attention and its scores over each kind of cache (NN_KV_*) of 50, 302 and 600
 *                         positions for 1–24 rows, also with a window, the planted NaNs)
 *   arch_check --all-f16  every float bit pattern through nn_quant_f16 and nn_quant_f16f (their vector paths: F16C,
 *                         NEON's fcvtn)
 *   arch_check --isa      "built 0x.. cpu 0x..": nn_isa_built and nn_isa_cpu, the answer kernels.lua loads by; only
 *                         baseline code runs before it, so a build for sets the CPU lacks still answers
 *   arch_check --exact …  nn_exact(1) first (plan 7.14): an arm64 build with the fast path must then print x86's lines
 *   arch_check --values FILE   the linear kernels' and attention's outputs themselves into FILE, on inputs without
 *                         frand's large values (which are infinite as halves), for:
 *   arch_check --compare EXACT FAST   two such files: every row with no fast path the same bits; the others different
 *                         somewhere in every case (the path was taken) and within their tolerance (TOL, below), an error
 *                         being |fast − exact| over its row's largest |exact|; no NaN, no infinity. Exit 1 otherwise.
 * Every buffer ends at a page with no access: a kernel that reads or writes past one dies here. */
#define _DEFAULT_SOURCE   /* MAP_ANONYMOUS */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "lin_types.h"   /* (nnkern.h, and every type and linear kernel as data) */

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static FILE *values_to = NULL;   /* --values */
static float frand(void) {   /* mostly in (−2, 2), some exact zeros, −0, and a few large values (not with --values) */
    const uint64_t r = rnd();
    switch (r % 64) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: if (!values_to) return (float)((int64_t)(r >> 40) - (1 << 23)) * 4.0f;
    /* fall through */
    default: return ((float)(r >> 40) / (float)(1 << 24)) * 4.0f - 2.0f;
    }
}
static uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
static int bad = 0;
static void line_of(const char *name, const char *shape, uint64_t h1, uint64_t h3, int fast) {
    printf("%s %s %016llx%s\n", name, shape, (unsigned long long)h1, fast ? " fast" : "");
    if (h1 != h3) { printf("THREADS-DIFFER %s %s %016llx\n", name, shape, (unsigned long long)h3); bad = 1; }
}
static void line(const char *name, const char *shape, uint64_t h1, uint64_t h3) { line_of(name, shape, h1, h3, 0); }
/* n zero bytes that end at a page with no access (n a multiple of what is read there: the kernels take any address) */
static struct { char *p, *base; size_t len; } live[64];
static void *zalloc(size_t n) {
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE), len = (n + pg - 1) / pg * pg + pg;
    char *base = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED || mprotect(base + len - pg, pg, PROT_NONE)) { perror("mmap"); exit(2); }
    for (int i = 0; i < 64; i++)
        if (!live[i].base) {
            live[i].p = base + len - pg - n; live[i].base = base; live[i].len = len;
            return live[i].p;
        }
    fprintf(stderr, "arch_check: more than 64 buffers\n");
    exit(2);
}
static void zfree(void *p) {
    for (int i = 0; i < 64; i++)
        if (live[i].base && live[i].p == (char *)p) { munmap(live[i].base, live[i].len); live[i].base = NULL; return; }
    fprintf(stderr, "arch_check: zfree of what zalloc did not give\n");
    exit(2);
}
/* --values: rows of width floats under a name and a shape; the first `fast` of them may take a fast path */
struct rec { char name[32], shape[32]; int32_t rows, width, fast; };
static void values(const char *name, const char *shape, const float *v, int rows, int width, int fast) {
    struct rec r = { .rows = rows, .width = width, .fast = fast };
    if (!values_to) return;
    snprintf(r.name, sizeof r.name, "%s", name);
    snprintf(r.shape, sizeof r.shape, "%s", shape);
    if (fwrite(&r, sizeof r, 1, values_to) != 1 || fwrite(v, 4, (size_t)rows * width, values_to) != (size_t)rows * width) {
        perror("arch_check: --values");
        exit(2);
    }
}
/* every float a number or luamemo's one NaN (LuaJIT misreads another) */
static void canonical(const char *name, const char *shape, const float *v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t b;
        memcpy(&b, v + i, 4);
        if (v[i] != v[i] && b != 0x7fc00000u) {
            printf("RAW-NAN %s %s value %zu 0x%08x\n", name, shape, i, b);
            bad = 1;
            return;
        }
    }
}
/* a kernel's rows × width outputs at 1 and at 3 threads: the line, the NaNs, the values */
static void result(const char *name, const char *shape, const float *v1, const float *v3, int rows, int width, int fast) {
    const size_t n = (size_t)rows * width;
    line_of(name, shape, fnv(v1, n * 4), fnv(v3, n * 4), fast > 0);
    canonical(name, shape, v1, n);
    values(name, shape, v1, rows, width, fast);
}
/* how many of a call's rows, from the first, may have other bits on the fast path of a build that has one: every row of
 * a matmul over Q8_0 input — but the repacked types' exact kernels already add a block's products as one integer, as
 * the fast batch does, so there only one row of 4 to 256 blocks (fast_linear.h's step, 4 lanes) may differ; of
 * attention the blocks of NN_ATTN_BLOCK rows, but not a last one of fewer than 4, and only heads of a multiple of 8
 * values, up to 256 */
static int linear_fast(const struct lin_type *L, int rows, int d_in) {
    if (strcmp(L->vec, "q8_0")) return 0;
    return L->gran == 1 || (rows == 1 && d_in >= 4 * 32 && d_in <= 256 * 32) ? rows : 0;
}
static int attn_fast(int n, int hd) {
    const int rest = n % NN_ATTN_BLOCK;
    return hd % 8 || hd > 256 ? 0 : rest < 4 ? n - rest : n;
}
static void put_f16(uint8_t *p, float f) { const uint16_t h = nn_f32_to_f16(f); memcpy(p, &h, 2); }
static float small_scale(void) { return ((float)(rnd() >> 40) / (float)(1 << 24)) * 0.05f + 0.001f; }

/* n values of weights of a type: random bytes with every scale field a valid half; the float types from frand */
static void fill_w(const char *name, uint8_t *w, int n) {
    const struct val_type *t = val_type(name);
    const size_t nb = val_bytes(name, n);
    for (size_t i = 0; i < nb; i++) w[i] = (uint8_t)rnd();
    for (int b = 0; b < n / t->block; b++)
        for (int k = 0; k < t->nscale; k++) put_f16(w + (size_t)t->bytes * b + t->scale_off[k], small_scale());
    if (t->block > 1) return;
    for (int i = 0; i < n; i++) {
        const float f = frand();
        const uint16_t h = !strcmp(name, "f16") ? nn_f32_to_f16(f) : nn_f32_to_bf16(f);
        if (t->bytes == 4) memcpy(w + 4 * i, &f, 4); else memcpy(w + 2 * i, &h, 2);
    }
}

static void quant(const char *v, const float *x, int rows, int n, void *out) {
    if (!strcmp(v, "f32")) memcpy(out, x, (size_t)rows * n * 4);
    else if (!strcmp(v, "f16")) nn_quant_f16(x, rows, n, out);
    else if (!strcmp(v, "bf16")) nn_quant_bf16(x, rows, n, out);
    else if (!strcmp(v, "f16f")) nn_quant_f16f(x, rows, n, out);
    else if (!strcmp(v, "bf16f")) nn_quant_bf16f(x, rows, n, out);
    else if (!strcmp(v, "q8_0")) nn_quant_q8_0(x, rows, n, out);
    else if (!strcmp(v, "q8_k")) nn_quant_q8_k(x, rows, n, out);
    else { fprintf(stderr, "arch_check: no conversion to %s\n", v); exit(2); }
}

/* a linear kernel at one size, with and without a bias; and the input conversion it reads */
static void linear_case(const struct lin_type *L, int rows, int d_in, int d_out) {
    uint8_t *W = zalloc(val_bytes(L->wtype, (size_t)d_in * d_out));
    fill_w(L->wtype, W, d_in * d_out);
    float *x = zalloc((size_t)rows * d_in * 4), *bias = zalloc(d_out * 4);
    for (int i = 0; i < rows * d_in; i++) x[i] = frand();
    for (int i = 0; i < d_out; i++) bias[i] = frand();
    const size_t xb = val_bytes(L->vec, (size_t)rows * d_in);
    void *xq = zalloc(xb);
    quant(L->vec, x, rows, d_in, xq);
    float *o1 = zalloc((size_t)rows * d_out * 4), *o3 = zalloc((size_t)rows * d_out * 4);
    for (int with_bias = 0; with_bias < 2; with_bias++) {
        nn_threads(1); L->fn(xq, rows, d_in, W, d_out, with_bias ? bias : NULL, o1);
        nn_threads(3); L->fn(xq, rows, d_in, W, d_out, with_bias ? bias : NULL, o3);
        char shape[64], name[64];
        snprintf(shape, sizeof shape, "%dx%dx%d%s", rows, d_in, d_out, with_bias ? "+b" : "");
        snprintf(name, sizeof name, "linear_%s", L->name);
        result(name, shape, o1, o3, rows, d_out, linear_fast(L, rows, d_in));
    }
    char qn[64], qs[64];
    snprintf(qn, sizeof qn, "quant_%s", L->vec);
    snprintf(qs, sizeof qs, "%dx%d", rows, d_in);
    const uint64_t hq = fnv(xq, xb);
    line(qn, qs, hq, hq);
    zfree(W); zfree(x); zfree(bias); zfree(xq); zfree(o1); zfree(o3);
}
/* one row of more blocks than the step's kernel holds (nnkern.c's Q8_ROW_MAX, 256): it goes to the batch's, so a build
 * on its fast path gives the first of two rows' bits */
static void long_row(const struct lin_type *L) {
    enum { DI = 320 * 32, DO = 8 };
    uint8_t *W = zalloc(val_bytes(L->wtype, DI * DO)), *xq = zalloc(val_bytes("q8_0", 2 * DI));
    float *x = zalloc(2 * DI * 4), *o1 = zalloc(DO * 4), *o3 = zalloc(DO * 4), *two = zalloc(2 * DO * 4);
    fill_w(L->wtype, W, DI * DO);
    for (int i = 0; i < 2 * DI; i++) x[i] = frand();
    nn_quant_q8_0(x, 2, DI, xq);
    nn_threads(1); L->fn(xq, 1, DI, W, DO, NULL, o1);
    nn_threads(3); L->fn(xq, 1, DI, W, DO, NULL, o3);
    L->fn(xq, 2, DI, W, DO, NULL, two);
    char name[32];
    snprintf(name, sizeof name, "linear_%s", L->name);
    result(name, "long_row", o1, o3, 1, DO, linear_fast(L, 1, DI));
    if (!nn_exact(-1) && memcmp(o1, two, DO * 4)) { printf("LONG-ROW %s: not the batch's bits\n", name); bad = 1; }
    zfree(W); zfree(xq); zfree(x); zfree(o1); zfree(o3); zfree(two);
}
/* every linear type: three shapes (a tail for the float types), 1–40 rows (a step, the tiles, the outer product,
 * the K-quant tiles from 8); those with a fast path also past its passes of 64 rows and 256 outputs (fast_linear.h's
 * FQ_ROWS, FQ_OUTS), both ending in part of a tile (a repacked type's outputs, a multiple of 8, in a whole one), and at
 * one long row */
static void linear_cases(void) {
    static const int ROWS[] = { 1, 2, 3, 5, 8, 17, 40 };
    for (int c = 0; c < N_LIN_TYPES; c++) {
        const struct lin_type *L = &LIN_TYPES[c];
        const int blk = val_type(L->wtype)->block;
        /* { row length, outputs }; the last: rows past a chunk of blocks (nnkern.c unpacks 8 of 256 values, 32 of 32, and
         * carries its accumulators over) and outputs that end in part of a tile of 16 */
        const int shapes[][2] = { { blk == 1 ? 100 : blk * 3, 48 }, { blk == 1 ? 576 : blk * 6, 48 },
                                  { blk == 256 ? 9 * 256 : 33 * 32, L->gran == 8 ? 24 : 17 } };
        for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++)
            for (size_t ri = 0; ri < sizeof ROWS / sizeof ROWS[0]; ri++)
                if (ROWS[ri] >= L->min_rows) linear_case(L, ROWS[ri], shapes[si][0], shapes[si][1]);
        if (strcmp(L->vec, "q8_0")) continue;
        linear_case(L, 70, 64, L->gran == 8 ? 272 : 267);
        long_row(L);
    }
}

/* the scalar conversions: a prime stride over every float bit pattern, every half */
static void conversions(void) {
    uint64_t h16 = 0xcbf29ce484222325ull, hb = h16, hf = h16;
    for (uint64_t u = 0; u < (1ull << 32); u += 65521) {
        float f;
        const uint32_t b = (uint32_t)u;
        memcpy(&f, &b, 4);
        const uint16_t a = nn_f32_to_f16(f), c = nn_f32_to_bf16(f);
        h16 = (h16 ^ a) * 0x100000001b3ull;
        hb = (hb ^ c) * 0x100000001b3ull;
    }
    for (uint32_t h = 0; h < 65536; h++) {
        const float f = nn_f16_to_f32((uint16_t)h);
        uint32_t b;
        memcpy(&b, &f, 4);
        hf = (hf ^ b) * 0x100000001b3ull;
    }
    line("f32_to_f16", "sweep", h16, h16);
    line("f32_to_bf16", "sweep", hb, hb);
    line("f16_to_f32", "all", hf, hf);
}

/* the row conversions' vector lanes on special values (frand makes no NaN): quiet and signalling NaNs with payloads
 * and either sign, infinities, zeros, subnormals, F16's edges (its largest, the halfway points to infinity and to
 * 2^-24), BF16's rounding ties; then random bit patterns. 67 values: the vector loops and a tail. */
static void special_rows(void) {
    static const uint32_t FIX[] = {
        0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff812345u, 0x7fbfffffu, 0x7fe00001u, 0x7f800000u, 0xff800000u,
        0x00000000u, 0x80000000u, 0x00000001u, 0x807fffffu, 0x33000000u, 0x33000001u, 0xb3800000u, 0x38800000u,
        0x387fffffu, 0x477fe000u, 0x477fefffu, 0x477ff000u, 0xc77ff000u, 0x3f801000u, 0x3f803000u, 0x3f808000u,
        0x3f818000u, 0x3f800000u,
    };
    enum { N = 67 };
    const size_t nf = sizeof FIX / sizeof FIX[0];
    float x[N], f[N];
    uint16_t h[N];
    for (size_t i = 0; i < N; i++) {
        const uint32_t b = i < nf ? FIX[i] : (uint32_t)rnd();
        memcpy(x + i, &b, 4);
    }
    nn_quant_f16(x, 1, N, h);
    line("quant_f16", "specials", fnv(h, sizeof h), fnv(h, sizeof h));
    nn_quant_f16f(x, 1, N, f);
    line("quant_f16f", "specials", fnv(f, sizeof f), fnv(f, sizeof f));
    nn_quant_bf16(x, 1, N, h);
    line("quant_bf16", "specials", fnv(h, sizeof h), fnv(h, sizeof h));
    nn_quant_bf16f(x, 1, N, f);
    line("quant_bf16f", "specials", fnv(f, sizeof f), fnv(f, sizeof f));
}

static void dequants(void) {
    static const struct { const char *t; void (*fn)(const void *, int, float *); int n; } D[] = {
        { "f16", nn_dequant_f16, 1000 }, { "bf16", nn_dequant_bf16, 1000 }, { "q8_0", nn_dequant_q8_0, 32 * 40 },
        { "q5_0", nn_dequant_q5_0, 32 * 40 }, { "iq4_nl", nn_dequant_iq4_nl, 32 * 40 },
        { "q4_0", nn_dequant_q4_0, 32 * 40 },
        { "q4_k", nn_dequant_q4_k, 256 * 5 },
        { "q2_k", nn_dequant_q2_k, 256 * 5 }, { "q3_k", nn_dequant_q3_k, 256 * 5 }, { "q5_k", nn_dequant_q5_k, 256 * 5 },
        { "q6_k", nn_dequant_q6_k, 256 * 5 }, { "iq4_xs", nn_dequant_iq4_xs, 256 * 5 },
    };
    for (size_t i = 0; i < sizeof D / sizeof D[0]; i++) {
        uint8_t *w = zalloc(val_bytes(D[i].t, D[i].n));
        fill_w(D[i].t, w, D[i].n);
        float *o = zalloc((size_t)D[i].n * 4);
        D[i].fn(w, D[i].n, o);
        char name[64], shape[32];
        snprintf(name, sizeof name, "dequant_%s", D[i].t);
        snprintf(shape, sizeof shape, "%d", D[i].n);
        const uint64_t h = fnv(o, (size_t)D[i].n * 4);
        line(name, shape, h, h);
        zfree(w); zfree(o);
    }
}

/* an operation on `o` in place, from n bytes of graph_ops' x, with 1 thread (in o1) and with 3 (in o3): its line */
#define IN_PLACE(name, shape, n, call)                                                                              \
    do {                                                                                                            \
        for (int threads = 1; threads <= 3; threads += 2) {                                                         \
            float *o = threads == 1 ? o1 : o3;                                                                      \
            memcpy(o, x, (n));                                                                                      \
            nn_threads(threads);                                                                                    \
            call;                                                                                                   \
        }                                                                                                           \
        line((name), (shape), fnv(o1, (n)), fnv(o3, (n)));                                                          \
    } while (0)
static void graph_ops(void) {
    const int rows = 40, n = 576, hd = 64, heads = 9;
    float *x = zalloc((size_t)rows * n * 4), *y = zalloc((size_t)rows * n * 4), *w = zalloc(n * 4), *b = zalloc(n * 4);
    float *o1 = zalloc((size_t)rows * n * 4), *o3 = zalloc((size_t)rows * n * 4);
    for (int i = 0; i < rows * n; i++) { x[i] = frand(); y[i] = frand(); }
    for (int i = 0; i < n; i++) { w[i] = frand(); b[i] = frand(); }
    const size_t bytes = (size_t)rows * n * 4;
    nn_threads(1); nn_rms_norm(x, rows, n, 1e-5f, w, o1);
    nn_threads(3); nn_rms_norm(x, rows, n, 1e-5f, w, o3);
    line("rms_norm", "40x576", fnv(o1, bytes), fnv(o3, bytes));
    nn_threads(1); nn_swiglu(x, y, rows, n, o1);
    nn_threads(3); nn_swiglu(x, y, rows, n, o3);
    line("swiglu", "40x576", fnv(o1, bytes), fnv(o3, bytes));
    /* the exponential over every sign, exponent and top 7 bits of a float (NaN and infinity too), then finely where it
     * neither vanishes nor overflows; times 1, so the outputs are x / (1 + e^−x) itself */
    enum { SWEEP = 1 << 16 };
    float *g = zalloc(SWEEP * 4), *u = zalloc(SWEEP * 4), *e1 = zalloc(SWEEP * 4), *e3 = zalloc(SWEEP * 4);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < SWEEP; i++) {
            const uint32_t bits = ((uint32_t)i << 16) | (uint32_t)(i * 40503u & 0xffffu);
            if (pass == 0) memcpy(g + i, &bits, 4); else g[i] = ((float)i - 32768.0f) * (1.0f / 256.0f);
            u[i] = 1.0f;
        }
        nn_threads(1); nn_swiglu(g, u, 1, SWEEP, e1);
        nn_threads(3); nn_swiglu(g, u, 1, SWEEP, e3);
        line("swiglu", pass ? "-128..128" : "every_exponent", fnv(e1, SWEEP * 4), fnv(e3, SWEEP * 4));
    }
    zfree(g); zfree(u); zfree(e1); zfree(e3);
    IN_PLACE("add", "40x576", bytes, nn_add(o, y, rows * n));
    nn_layer_norm(x, n, 1e-12f, w, b, o1);
    line("layer_norm", "576", fnv(o1, n * 4), fnv(o1, n * 4));
    nn_gelu(x, rows * n, o1);
    line("gelu", "40x576", fnv(o1, bytes), fnv(o1, bytes));
    float *s = zalloc(512 * 4);
    for (int i = 0; i < 300; i++) s[i] = frand() * 4;
    nn_softmax(s, 300, 512, 0.125f);
    line("softmax", "300/512", fnv(s, 512 * 4), fnv(s, 512 * 4));
    float *cache = zalloc((size_t)rows * hd * 2 * 4);
    nn_rope_cache(7, rows, 10000.0f, hd, cache);
    line("rope_cache", "40x64", fnv(cache, (size_t)rows * hd * 4), fnv(cache, (size_t)rows * hd * 4));
    const size_t rb = (size_t)rows * heads * hd * 4;
    IN_PLACE("rope", "40x9x64", rb, nn_rope(o, rows, heads, hd, hd, 0, cache));
    /* (three heads' values as one: its first 64 of 192 turn) */
    IN_PLACE("rope_halves", "40x3x64of192", rb, nn_rope(o, rows, heads / 3, hd * 3, hd, 1, cache));
    IN_PLACE("fwht", "40x576/64", rb, nn_fwht(o, rows, heads * hd, hd));
    zfree(x); zfree(y); zfree(w); zfree(b); zfree(o1); zfree(o3); zfree(s); zfree(cache);
}

/* delta.h: a gated delta net's operations (and silu), the head sizes with and without a rest past the last 64 values,
 * the state too. libm's expf and logf answer alike on the platforms compared here (glibc). */
static void delta_cases(void) {
    static const struct { int rows, heads, kheads, n; } SH[] = {
        { 1, 16, 16, 128 }, { 40, 4, 2, 128 }, { 17, 3, 1, 99 }, { 20, 6, 3, 16 }, { 9, 2, 2, 7 },
    };
    char shape[64];
    for (size_t si = 0; si < sizeof SH / sizeof SH[0]; si++) {
        const int rows = SH[si].rows, heads = SH[si].heads, kh = SH[si].kheads, n = SH[si].n, w = (2 * kh + heads) * n;
        enum { TAPS = 4 };
        const size_t nx = (size_t)rows * w, ns = (size_t)heads * n * n, no = (size_t)rows * heads * n, ng = (size_t)rows * heads;
        float *in = zalloc(((size_t)rows + TAPS - 1) * w * 4), *tap = zalloc((size_t)TAPS * w * 4);
        float *alpha = zalloc(ng * 4), *beta = zalloc(ng * 4), *dt = zalloc(heads * 4), *a = zalloc(heads * 4), *S0 = zalloc(ns * 4);
        for (size_t i = 0; i < ((size_t)rows + TAPS - 1) * w; i++) in[i] = frand();
        for (size_t i = 0; i < (size_t)TAPS * w; i++) tap[i] = frand() * 0.5f;
        for (size_t i = 0; i < ng; i++) { alpha[i] = frand() * 9; beta[i] = frand(); }
        for (int h = 0; h < heads; h++) { dt[h] = frand(); a[h] = -small_scale(); }
        for (size_t i = 0; i < ns; i++) S0[i] = frand();
        float *x[2], *g[2], *b[2], *S[2], *o[2], *c[2];
        for (int t = 0; t < 2; t++) {
            x[t] = zalloc(nx * 4); c[t] = zalloc(nx * 4); g[t] = zalloc(ng * 4); b[t] = zalloc(ng * 4); S[t] = zalloc(ns * 4); o[t] = zalloc(no * 4);
            memcpy(g[t], alpha, ng * 4); memcpy(b[t], beta, ng * 4); memcpy(S[t], S0, ns * 4);
            nn_threads(t ? 3 : 1);
            nn_conv(in, rows, w, tap, TAPS, c[t]);
            nn_silu(c[t], rows, w, x[t]);
            nn_delta_gates(g[t], b[t], rows, heads, dt, a);
        }
        snprintf(shape, sizeof shape, "n%d_%d/%dx%d", rows, heads, kh, n);
        line("conv", shape, fnv(c[0], nx * 4), fnv(c[1], nx * 4));
        line("silu", shape, fnv(x[0], nx * 4), fnv(x[1], nx * 4));
        line("delta_gates", "g", fnv(g[0], ng * 4), fnv(g[1], ng * 4));
        line("delta_gates", "b", fnv(b[0], ng * 4), fnv(b[1], ng * 4));
        for (int t = 0; t < 2; t++) {
            const struct nn_delta args = { S[t], x[t], g[t], b[t], o[t], rows, heads, kh, n, 1e-6f };
            nn_threads(t ? 3 : 1);
            nn_delta(&args);
        }
        line("delta", shape, fnv(o[0], no * 4), fnv(o[1], no * 4));
        line("delta", "unit", fnv(x[0], nx * 4), fnv(x[1], nx * 4));
        /* (the state by value: a NaN in it may be any NaN. No input here makes one, and the check says so) */
        for (size_t i = 0; i < ns; i++) if (S[0][i] != S[0][i]) { printf("NAN-STATE %s\n", shape); bad = 1; break; }
        line("delta", "state", fnv(S[0], ns * 4), fnv(S[1], ns * 4));
        for (int t = 0; t < 2; t++) { nn_threads(t ? 3 : 1); nn_gate(o[t], in, (int)no); }
        line("gate", shape, fnv(o[0], no * 4), fnv(o[1], no * 4));
        for (int t = 0; t < 2; t++) { zfree(x[t]); zfree(c[t]); zfree(g[t]); zfree(b[t]); zfree(S[t]); zfree(o[t]); }
        zfree(in); zfree(tap); zfree(alpha); zfree(beta); zfree(dt); zfree(a); zfree(S0);
    }
}

/* codes.h: whole-number matmuls and what makes their inputs. The same bits everywhere, the fast path has none of it. */
static void codes_cases(void) {
    static const struct { int bits, d_in, d_out; } SH[] = {   /* (one group a row and a tile; several; past a chunk) */
        { 2, 16, 16 }, { 2, 1536, 336 }, { 4, 8, 16 }, { 4, 1000, 336 }, { 8, 4, 16 }, { 8, 1532, 336 },
    };
    static const int NS[] = { 1, 2, 3, 4, 9 };
    char shape[64], name[32];
    for (size_t si = 0; si < sizeof SH / sizeof SH[0]; si++)
        for (size_t ni = 0; ni < sizeof NS / sizeof NS[0]; ni++) {
            const int bits = SH[si].bits, d_in = SH[si].d_in, d_out = SH[si].d_out, n = NS[ni];
            const size_t wb = (size_t)d_in * bits / 8 * d_out, no = (size_t)n * d_out;
            uint8_t *W = zalloc(wb);
            for (size_t i = 0; i < wb; i++) W[i] = (uint8_t)(rnd() >> 32);
            float *m = zalloc(d_out * 4), *o1 = zalloc(no * 4), *o3 = zalloc(no * 4);
            /* (sizes that leave codes inside −128 … 127 and some past both ends) */
            for (int j = 0; j < d_out; j++) m[j] = small_scale() * (bits == 2 ? 0.1f : bits == 4 ? 0.01f : 0.001f);
            int8_t *x = zalloc((size_t)n * d_in), *q1 = zalloc(no), *q3 = zalloc(no);
            int32_t *sum = zalloc(n * 4);
            for (int r = 0; r < n; r++)
                for (int i = 0; i < d_in; i++) sum[r] += x[(size_t)r * d_in + i] = (int8_t)(rnd() >> 32);
            for (int mode = 0; mode < 3; mode++) {   /* codes, floats, and two rows as one of 16 bits */
                if (mode == 2 && !(bits == 2 && n == 2)) continue;
                struct nn_codes_linear a = { .x = x, .sum = sum, .W = W, .m = m, .bits = bits, .rows = n, .d_in = d_in,
                                             .d_out = d_out, .round = mode == 0, .wide = mode == 2, .f = 0.37f };
                const size_t rows = mode == 2 ? 1 : n;
                a.q = mode ? NULL : q1; a.out = o1;
                nn_threads(1); nn_codes_linear(&a);
                a.q = mode ? NULL : q3; a.out = o3;
                nn_threads(3); nn_codes_linear(&a);
                snprintf(shape, sizeof shape, "n%d_%dx%d", n, d_in, d_out);
                snprintf(name, sizeof name, "codes_%s_%dbit", mode == 0 ? "round" : mode == 1 ? "float" : "wide", bits);
                line(name, shape, fnv(o1, rows * d_out * 4), fnv(o3, rows * d_out * 4));
                if (mode == 0) line(name, "codes", fnv(q1, no), fnv(q3, no));
            }
            zfree(W); zfree(m); zfree(o1); zfree(o3); zfree(x); zfree(q1); zfree(q3); zfree(sum);
        }
    /* rows above rows_par's threshold (16,384 values), 1531: a tail in every vector width */
    enum { R = 13, N = 1531, ALL = R * N };
    float *x = zalloc(ALL * 4), *T = zalloc(256 * 4), *o1 = zalloc(ALL * 4), *o3 = zalloc(ALL * 4);
    int8_t *g = zalloc(ALL), *u = zalloc(ALL), *q1 = zalloc(ALL), *q3 = zalloc(ALL);
    int32_t *s1 = zalloc(R * 4), *s3 = zalloc(R * 4);
    for (int i = 0; i < ALL; i++) { x[i] = frand(); g[i] = (int8_t)(rnd() >> 32); u[i] = (int8_t)(rnd() >> 32); }
    for (int i = 0; i < 256; i++) T[i] = frand();
    static const char *const MADE[] = { "codes", "codes_gate", "codes_gatef" };
    for (int k = 0; k < 3; k++) {
        int count[2];
        for (int t = 0; t < 2; t++) {
            int8_t *q = t ? q3 : q1;
            int32_t *s = t ? s3 : s1;
            nn_threads(t ? 3 : 1);
            count[t] = k == 0 ? nn_codes(x, R, N, 51.3f, q, s) : k == 1 ? nn_codes_gate(g, u, T, R, N, q, s)
                              : nn_codes_gatef(g, x, T, R, N, q, s);
        }
        line(MADE[k], "13x1531", fnv(q1, ALL), fnv(q3, ALL));
        line(MADE[k], "sums", fnv(s1, R * 4), fnv(s3, R * 4));
        line(MADE[k], "nans", (uint64_t)count[0], (uint64_t)count[1]);
    }
    const float step = nn_codes16(x, ALL / 2, q1, s1);   /* (two rows of codes) */
    uint32_t sb;
    memcpy(&sb, &step, 4);
    line("codes16", "9951", fnv(q1, ALL / 2 * 2), fnv(q1, ALL / 2 * 2));
    line("codes16", "step", sb, sb);
    line("codes16", "sums", fnv(s1, 8), fnv(s1, 8));
    for (int bits = 2; bits <= 8; bits *= 2)
        for (int add = 0; add < 2; add++) {
            enum { NR = 1536 };
            uint8_t *W = zalloc(NR * 8 / 4 * 16);   /* (the widest: 384 groups 64 bytes apart) */
            for (int i = 0; i < NR * 2 * 16; i++) W[i] = (uint8_t)(rnd() >> 32);
            for (int i = 0; i < NR; i++) o1[i] = x[i];
            nn_codes_row(W, 64, bits, NR, 0.0123f, add, o1);
            snprintf(shape, sizeof shape, "%dbit_%s", bits, add ? "added" : "set");
            line("codes_row", shape, fnv(o1, NR * 4), fnv(o1, NR * 4));
            zfree(W);
        }
    memcpy(o1, x, ALL * 4);
    memcpy(o3, x, ALL * 4);
    nn_threads(1); nn_scale(o1, ALL, 39.19f);
    nn_threads(3); nn_scale(o3, ALL, 39.19f);
    line("scale", "19903", fnv(o1, ALL * 4), fnv(o3, ALL * 4));
    zfree(x); zfree(T); zfree(o1); zfree(o3); zfree(g); zfree(u); zfree(q1); zfree(q3); zfree(s1); zfree(s3);
}

static void attention_cases(void) {
    const int nh = 6, group = 3, nkv = nh / group;
    /* (rows: a step; less than the 4 fast_attn.h takes; 4; a last block of 3; one of 8) */
    static const int NPOS[] = { 50, 302, 600 }, NS[] = { 1, 3, 4, 19, 24 };
    static const struct { const char *name; int kind, hd, tight, npos; } CASES[] = {
        /* (tight: npad = npos; npos: how many of NPOS — the first is enough where only the head's size is new) */
        { "f32", NN_KV_F32, 64, 0, 3 }, { "f16", NN_KV_F16, 64, 0, 3 }, { "q8_0", NN_KV_Q8_0, 64, 0, 3 },
        { "f32_h32", NN_KV_F32, 32, 0, 3 },    /* (MiniLM's) */
        { "f32_h80", NN_KV_F32, 80, 0, 3 },    /* (64 values as lanes, 16 one by one) */
        { "f16_h24", NN_KV_F16, 24, 0, 3 },    /* (fast_attn.h: less than the 32 values it widens after) */
        { "f16_h256", NN_KV_F16, 256, 0, 1 },  /* (the widest it takes; then the first wider ones, and heads that end in 4) */
        { "f16_h264", NN_KV_F16, 264, 0, 1 }, { "f32_h264", NN_KV_F32, 264, 0, 1 },
        { "f16_h12", NN_KV_F16, 12, 0, 1 }, { "f32_h12", NN_KV_F32, 12, 0, 1 },
        { "f16_tight", NN_KV_F16, 64, 1, 3 }, { "f32_tight", NN_KV_F32, 32, 1, 3 },
    };
    for (size_t ci = 0; ci < sizeof CASES / sizeof CASES[0]; ci++)
        for (int pi = 0; pi < CASES[ci].npos; pi++) {
            const char *const cname = CASES[ci].name;
            const int kind = CASES[ci].kind, hd = CASES[ci].hd;
            const int npos = NPOS[pi], ctx = (npos + 255) / 256 * 256, npad = CASES[ci].tight ? npos : ctx;
            const int es = kind == NN_KV_F32 ? 4 : 2;
            const int W = nkv * hd;
            float *kv = zalloc((size_t)ctx * W * 4);
            for (int i = 0; i < npos * W; i++) kv[i] = frand();
            uint8_t *Kc = zalloc((size_t)ctx * W * es), *Vc = zalloc((size_t)ctx * W * es);
            store_k(kind, kv, npos, W, Kc);
            for (int i = 0; i < npos * W; i++) kv[i] = frand();
            nn_store_v(kind, kv, npos, W, Vc, 0);
            char ps[16], name[32];
            snprintf(ps, sizeof ps, "%d", npos);
            snprintf(name, sizeof name, "store_v_%s", cname);
            line(name, ps, fnv(Vc, (size_t)ctx * W * es), fnv(Vc, (size_t)ctx * W * es));
            float *S = zalloc((size_t)NN_ATTN_SLOTS * NN_ATTN_BLOCK * (npad + hd) * 4);
            /* causal (a language model's mask), not (BERT's: every row sees all npos positions), and causal with a
             * window of 45 positions: some of a cache of 50, and of the others whole blocks of V left out */
            static const struct { const char *name; int causal, window; } MASK[] = { { "", 1, 0 }, { "_all", 0, 0 }, { "_window", 1, 45 } };
            for (size_t mi = 0; mi < sizeof MASK / sizeof MASK[0]; mi++)
                for (size_t ni = 0; ni < sizeof NS / sizeof NS[0]; ni++) {
                    const int n = NS[ni], causal = MASK[mi].causal, window = MASK[mi].window;
                    float *Q = zalloc((size_t)n * nh * hd * 4), *A1 = zalloc((size_t)n * nh * hd * 4),
                          *A3 = zalloc((size_t)n * nh * hd * 4);
                    /* (the scores too: a last bit of K · q rarely shows in an output, softmax rounds it away) */
                    const size_t sb = (size_t)n * nh * npad * 4;
                    float *S1 = zalloc(sb), *S3 = zalloc(sb);
                    for (int i = 0; i < n * nh * hd; i++) Q[i] = frand();
                    struct nn_attn at = { .kv = kind, .causal = causal, .window = window, .Q = Q, .n = n, .nh = nh,
                                          .group = group, .hd = hd, .Kc = Kc, .Vc = Vc, .npos = npos, .npad = npad,
                                          .scale = 0.125f, .S = S, .kq = window ? NULL : S1, .A = A1 };
                    nn_threads(1);
                    nn_attention(&at);
                    at.A = A3;
                    at.kq = window ? NULL : S3;
                    nn_threads(3);
                    nn_attention(&at);
                    char shape[64];
                    snprintf(shape, sizeof shape, "n%d_pos%d", n, npos);
                    const int fast = attn_fast(n, hd) * nh;
                    snprintf(name, sizeof name, "attention_%s%s", cname, MASK[mi].name);
                    result(name, shape, A1, A3, n * nh, hd, fast);
                    snprintf(name, sizeof name, "scores_%s%s", cname, MASK[mi].name);
                    if (!window)   /* (a window's scores are not given out) */
                        result(name, shape, S1, S3, n * nh, npad, kind == NN_KV_Q8_0 ? 0 : fast);   /* (a Q8_0 K's: exact) */
                    zfree(Q); zfree(A1); zfree(A3); zfree(S1); zfree(S3);
                }
            zfree(kv); zfree(Kc); zfree(Vc); zfree(S);
        }
}

/* NaNs with a payload, as a hostile file can hold them: what comes out is a number or the one NaN (canonical) */
static const uint16_t NAN16 = 0x7d37;
static const uint32_t NAN32 = 0x7fa12345u;
/* in a weight's scale and an input's scale, of every type over Q8_0 input */
static void linear_nan_cases(void) {
    enum { DI = 32 * 5, DO = 24 };
    for (int t = 0; t < N_LIN_TYPES; t++) {
        const struct lin_type *L = &LIN_TYPES[t];
        if (strcmp(L->vec, "q8_0")) continue;
        const size_t wb = val_bytes(L->wtype, DI), xs = val_bytes("q8_0", DI);
        for (int rows = 1; rows <= 6; rows += 5) {
            uint8_t *W = zalloc(wb * DO), *xq = zalloc(xs * rows);
            float *x = zalloc((size_t)rows * DI * 4), *o1 = zalloc((size_t)rows * DO * 4), *o3 = zalloc((size_t)rows * DO * 4);
            fill_w(L->wtype, W, DI * DO);
            for (int i = 0; i < rows * DI; i++) x[i] = (float)(i % 7) - 3.0f;
            nn_quant_q8_0(x, rows, DI, xq);
            memcpy(W + 3 * wb + val_bytes(L->wtype, 32), &NAN16, 2);             /* weight row 3, block 1 */
            if (rows > 1) memcpy(xq + 4 * xs + val_bytes("q8_0", 128), &NAN16, 2);   /* input row 4, block 4 */
            nn_threads(1); L->fn(xq, rows, DI, W, DO, NULL, o1);
            nn_threads(3); L->fn(xq, rows, DI, W, DO, NULL, o3);
            char name[32], shape[32];
            snprintf(name, sizeof name, "linear_%s", L->name);
            snprintf(shape, sizeof shape, "nan_%d", rows);
            result(name, shape, o1, o3, rows, DO, linear_fast(L, rows, DI));
            for (int i = 0; i < rows * DO; i++)
                if ((o1[i] != o1[i]) != (i % DO == 3 || i / DO == 4)) {
                    printf("NAN-ROWS %s %s value %d\n", name, shape, i);
                    bad = 1;
                    break;
                }
            zfree(W); zfree(xq); zfree(x); zfree(o1); zfree(o3);
        }
    }
}
/* in K and V: past every row's positions nothing changes (the cache beyond them is never read), at a position the rows
 * see the outputs that read it are NaN */
static void attention_nan_cases(void) {
    static const struct { const char *name; int kind; } K[] = { { "f32", NN_KV_F32 }, { "f16", NN_KV_F16 }, { "q8_0", NN_KV_Q8_0 } };
    static const char *const PASS[] = { "nan_none", "nan_unseen", "nan_seen" };
    enum { HD = 32, NH = 2, N = 9, NPOS = 21, CTX = 256 };
    for (size_t t = 0; t < 3; t++) {
        const int kind = K[t].kind, vs = kind == NN_KV_F32 ? 4 : 2;
        const size_t ks = kind == NN_KV_Q8_0 ? val_bytes("q8_0", HD) : (size_t)HD * vs, W = NH * HD;
        uint8_t *Kc = zalloc(CTX * NH * ks), *Vc = zalloc(CTX * W * vs);
        float *kv = zalloc(NPOS * W * 4), *Q = zalloc(N * W * 4), *S = zalloc((size_t)NN_ATTN_SLOTS * NN_ATTN_BLOCK * (CTX + HD) * 4);
        float *kq = zalloc(N * NH * CTX * 4), *A[3];
        for (int i = 0; i < 3; i++) A[i] = zalloc(N * W * 4);
        for (size_t i = 0; i < NPOS * W; i++) kv[i] = (float)(rnd() % 1000) * 0.002f - 1.0f;
        for (size_t i = 0; i < N * W; i++) Q[i] = (float)(rnd() % 1000) * 0.002f - 1.0f;
        store_k(kind, kv, NPOS, W, Kc);
        nn_store_v(kind, kv, NPOS, W, Vc, 0);
        struct nn_attn at = { .kv = kind, .causal = 1, .Q = Q, .n = N, .nh = NH, .group = 1, .hd = HD, .Kc = Kc, .Vc = Vc,
                              .npos = NPOS, .npad = CTX, .scale = 0.2f, .S = S, .kq = kq };
        const void *const nan = vs == 4 ? (const void *)&NAN32 : (const void *)&NAN16;
        nn_threads(1);
        for (int pass = 0; pass < 3; pass++) {
            if (pass == 1)   /* past the last position */
                for (int j = NPOS; j < CTX; j++) {
                    for (size_t h = 0; h < NH; h++) memcpy(Kc + (j * NH + h) * ks, nan, vs);
                    for (size_t c = 0; c < W; c++) memcpy(Vc + (c * CTX + j) * vs, nan, vs);
                }
            if (pass == 2) {   /* head 0's K at position 3, head 1's V at position 2 */
                memcpy(Kc + 3 * NH * ks, nan, vs);
                memcpy(Vc + ((HD + 5) * CTX + 2) * vs, nan, vs);
            }
            at.A = A[pass];
            nn_attention(&at);
            char name[32];
            snprintf(name, sizeof name, "attention_%s", K[t].name);
            result(name, PASS[pass], A[pass], A[pass], N * NH, HD, attn_fast(N, HD) * NH);
            canonical(name, PASS[pass], kq, N * NH * CTX);
        }
        int nans = 0;
        for (size_t i = 0; i < N * W; i++) nans += A[2][i] != A[2][i];
        if (memcmp(A[0], A[1], N * W * 4) || nans != N * (HD + 1)) {   /* (all of head 0; output 5 of head 1) */
            printf("NAN-CACHE attention_%s: %d NaNs\n", K[t].name, nans);
            bad = 1;
        }
        zfree(Kc); zfree(Vc); zfree(kv); zfree(Q); zfree(S); zfree(kq);
        for (int i = 0; i < 3; i++) zfree(A[i]);
    }
}

/* How far from exact a fast row may be, by the start of its kernel's name: about three times what the inputs here give.
 * Halves (attention over an F16 cache) round at 2^-11, and these random values cancel in the sums far more than a
 * model's do. */
static const struct { const char *name; double tol; } TOL[] = {
    { "linear_", 4e-6 }, { "scores_f32", 1.6e-6 }, { "scores_f16", 1e-2 }, { "attention_f32", 4e-6 },
    { "attention_f16", 2e-2 }, { "attention_q8_0", 6e-3 },
};
static double tolerance(const char *name) {
    for (size_t t = 0; t < sizeof TOL / sizeof TOL[0]; t++)
        if (!strncmp(TOL[t].name, name, strlen(TOL[t].name))) return TOL[t].tol;
    return 0;
}
static int compare_values(const char *pa, const char *pb) {
    FILE *f[2] = { fopen(pa, "rb"), fopen(pb, "rb") };
    if (!f[0] || !f[1]) { perror("arch_check: --compare"); return 2; }
    struct { char name[32]; double worst; long n, differ; int fail; } k[128];  /* (n, differ: of the fast rows) */
    const int max = (int)(sizeof k / sizeof k[0]);
    int nk = 0;
    for (;;) {
        struct rec r[2];
        const size_t got = fread(&r[0], sizeof r[0], 1, f[0]), got1 = fread(&r[1], sizeof r[1], 1, f[1]);
        if (!got && !got1) break;
        if (got != got1 || memcmp(&r[0], &r[1], sizeof r[0])) { printf("arch_check: the files hold different cases\n"); return 1; }
        const size_t w = (size_t)r[0].width;
        float *v[2] = { zalloc(w * 4), zalloc(w * 4) };
        int i = 0;
        while (i < nk && strcmp(k[i].name, r[0].name)) i++;
        if (i == nk) {
            if (nk == max) { printf("arch_check: more than %d kernels\n", max); return 1; }
            memset(&k[nk], 0, sizeof k[nk]);
            memcpy(k[nk++].name, r[0].name, sizeof r[0].name);
        }
        const double tol = tolerance(r[0].name);
        const char *wrong = NULL;   /* the case's first failure */
        long taken = 0;
        for (int row = 0; row < r[0].rows; row++) {
            if (fread(v[0], 4, w, f[0]) != w || fread(v[1], 4, w, f[1]) != w) { printf("arch_check: a file ends early\n"); return 1; }
            double top = 0, err = 0;
            long differ = 0;
            int finite = 1;
            for (size_t c = 0; c < w; c++) {
                finite = finite && isfinite(v[0][c]) && isfinite(v[1][c]);
                top = fmax(top, fabs((double)v[0][c]));
                err = fmax(err, fabs((double)v[1][c] - v[0][c]));   /* (fmax drops a NaN: finite says so) */
                differ += memcmp(&v[0][c], &v[1][c], 4) != 0;
            }
            if (!finite && !wrong) wrong = "a NaN or an infinity";
            if (row >= r[0].fast) {
                if (differ && !wrong) wrong = "a row that has no fast path has other bits";
                continue;
            }
            const double e = err == 0 ? 0 : err / top;
            if (e > tol && !wrong) wrong = "past the tolerance";
            if (e > k[i].worst) k[i].worst = e;
            taken += differ;
            k[i].n += (long)w;
        }
        k[i].differ += taken;
        if (r[0].fast && !taken && !wrong) wrong = "the exact bits: the fast path was not taken";
        if (wrong) { printf("  FAIL %s %s: %s\n", r[0].name, r[0].shape, wrong); k[i].fail = 1; }
        zfree(v[0]); zfree(v[1]);
    }
    fclose(f[0]); fclose(f[1]);
    if (nk == 0) { printf("arch_check: nothing to compare\n"); return 1; }
    int fail = 0;
    for (int i = 0; i < nk; i++) {
        if (k[i].n)
            printf("%s %-24s worst %.2e (at most %.1e), %ld of %ld values differ\n", k[i].fail ? "  FAIL" : "  ok  ", k[i].name,
                   k[i].worst, tolerance(k[i].name), k[i].differ, k[i].n);
        fail |= k[i].fail;
    }
    return fail;
}

/* every float bit pattern through the row conversions to F16 and to F16 held as a float */
static void all_f16(void) {
    enum { CH = 1 << 20 };
    float *x = zalloc(CH * 4), *f = zalloc(CH * 4);
    uint16_t *h = zalloc(CH * 2);
    uint64_t hh = 0xcbf29ce484222325ull, hf = hh;
    nn_threads(1);
    for (uint64_t base = 0; base < (1ull << 32); base += CH) {
        for (uint32_t i = 0; i < CH; i++) { const uint32_t b = (uint32_t)(base + i); memcpy(x + i, &b, 4); }
        nn_quant_f16(x, 1, CH, h);
        nn_quant_f16f(x, 1, CH, f);
        hh = (hh ^ fnv(h, CH * 2)) * 0x100000001b3ull;
        hf = (hf ^ fnv(f, CH * 4)) * 0x100000001b3ull;
    }
    line("quant_f16", "all2^32", hh, hh);
    line("quant_f16f", "all2^32", hf, hf);
    zfree(x); zfree(f); zfree(h);
}

int main(int argc, char **argv) {
    if (nn_abi() != NN_ABI) { fprintf(stderr, "arch_check: ABI %d, header %d\n", nn_abi(), NN_ABI); return 2; }
    if (argc > 1 && !strcmp(argv[1], "--isa")) {
        printf("built 0x%x cpu 0x%x\n", nn_isa_built(), nn_isa_cpu());
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--exact")) {
        if (nn_exact(1) != 1) { fprintf(stderr, "arch_check: nn_exact(1) is refused\n"); return 2; }
        argc--; argv++;
    }
    if (argc > 1 && !strcmp(argv[1], "--all-f16")) { all_f16(); return bad; }
    if (argc > 3 && !strcmp(argv[1], "--compare")) return compare_values(argv[2], argv[3]);
    if (argc > 2 && !strcmp(argv[1], "--values")) {
        if (!(values_to = fopen(argv[2], "wb"))) { perror(argv[2]); return 2; }
        linear_cases();
        attention_cases();
        if (fclose(values_to)) { perror(argv[2]); return 2; }
        return bad;
    }
    if (argc > 1) { fprintf(stderr, "arch_check: unknown arguments (see the header)\n"); return 2; }
    conversions();
    special_rows();
    dequants();
    linear_cases();
    graph_ops();
    delta_cases();
    codes_cases();
    attention_cases();
    linear_nan_cases();
    attention_nan_cases();
    return bad;
}
