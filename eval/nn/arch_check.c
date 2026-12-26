/* eval/nn/arch_check.c — every kernel nnkern.h exports, on seeded inputs, at 1 and 3 threads (plan 7.7). Dev only;
 * eval/nn/arch_check.sh builds it with nnkern/nnkern.c (-DNN_STATIC) for x86-64 and arm64 and compares the outputs.
 *
 * One line per kernel and shape, "<name> <shape> <FNV-1a 64 of the output bytes>": two builds give the same bits iff
 * their lines are equal (plan D17: every build gives x86-64 AVX-512 ggml's bits, which eval/nn/kern_check.sh checks on
 * x86-64). The 1- and 3-thread outputs are compared here, a difference printed as THREADS-DIFFER and exit 1.
 *   arch_check            the kernels (conversions, special values through the row conversions, dequantisations,
 *                         every linear type at 1–40 rows, the graph ops,
 *                         attention and its scores over each kind of cache (NN_KV_*) of 50, 302 and 600 positions for
 *                         1–40 rows)
 *   arch_check --all-f16  every float bit pattern through nn_quant_f16 and nn_quant_f16f (their vector paths: F16C,
 *                         NEON's fcvtn)
 *   arch_check --isa      "built 0x.. cpu 0x..": nn_isa_built and nn_isa_cpu, the answer kernels.lua loads by; only
 *                         baseline code runs before it, so a build for sets the CPU lacks still answers */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lin_types.h"   /* (nnkern.h, and every type and linear kernel as data) */

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static float frand(void) {   /* mostly in (−2, 2), some exact zeros, −0, and a few large values */
    const uint64_t r = rnd();
    switch (r % 64) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return (float)((int64_t)(r >> 40) - (1 << 23)) * 4.0f;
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
static void line(const char *name, const char *shape, uint64_t h1, uint64_t h3) {
    printf("%s %s %016llx\n", name, shape, (unsigned long long)h1);
    if (h1 != h3) { printf("THREADS-DIFFER %s %s %016llx\n", name, shape, (unsigned long long)h3); bad = 1; }
}
static void *zalloc(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) { perror("calloc"); exit(2); } return p; }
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

/* every linear type: three shapes (a tail for the float types), 1–40 rows (a step, the tiles, the outer product,
 * the K-quant tiles from 8), with and without a bias; and the input conversion it reads */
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
            for (size_t ri = 0; ri < sizeof ROWS / sizeof ROWS[0]; ri++) {
                const int rows = ROWS[ri], d_in = shapes[si][0], d_out = shapes[si][1];
                if (rows < L->min_rows) continue;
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
                    line(name, shape, fnv(o1, (size_t)rows * d_out * 4), fnv(o3, (size_t)rows * d_out * 4));
                }
                char qn[64], qs[64];
                snprintf(qn, sizeof qn, "quant_%s", L->vec);
                snprintf(qs, sizeof qs, "%dx%d", rows, d_in);
                const uint64_t hq = fnv(xq, xb);
                line(qn, qs, hq, hq);
                free(W); free(x); free(bias); free(xq); free(o1); free(o3);
            }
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
        free(w); free(o);
    }
}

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
    free(g); free(u); free(e1); free(e3);
    memcpy(o1, x, bytes);
    memcpy(o3, x, bytes);
    nn_threads(1); nn_add(o1, y, rows * n);
    nn_threads(3); nn_add(o3, y, rows * n);
    line("add", "40x576", fnv(o1, bytes), fnv(o3, bytes));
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
    memcpy(o1, x, rb);
    memcpy(o3, x, rb);
    nn_threads(1); nn_rope_norm(o1, rows, heads, hd, cache);
    nn_threads(3); nn_rope_norm(o3, rows, heads, hd, cache);
    line("rope_norm", "40x9x64", fnv(o1, rb), fnv(o3, rb));
    memcpy(o1, x, rb);
    memcpy(o3, x, rb);
    nn_threads(1); nn_fwht(o1, rows, heads * hd, hd);
    nn_threads(3); nn_fwht(o3, rows, heads * hd, hd);
    line("fwht", "40x576/64", fnv(o1, rb), fnv(o3, rb));
    free(x); free(y); free(w); free(b); free(o1); free(o3); free(s); free(cache);
}

static void attention_cases(void) {
    const int nh = 6, group = 3, nkv = nh / group;
    static const int NPOS[] = { 50, 302, 600 }, NS[] = { 1, 4, 17, 40 };
    static const struct { const char *name; int kind, hd; } CASES[] = {
        { "f32", NN_KV_F32, 64 }, { "f16", NN_KV_F16, 64 }, { "q8_0", NN_KV_Q8_0, 64 },
        { "f32_h32", NN_KV_F32, 32 },   /* (MiniLM's) */
        { "f32_h80", NN_KV_F32, 80 },   /* (64 values as lanes, 16 one by one) */
    };
    for (size_t ci = 0; ci < sizeof CASES / sizeof CASES[0]; ci++)
        for (size_t pi = 0; pi < sizeof NPOS / sizeof NPOS[0]; pi++) {
            const char *const cname = CASES[ci].name;
            const int kind = CASES[ci].kind, hd = CASES[ci].hd;
            const int npos = NPOS[pi], npad = (npos + 255) / 256 * 256, ctx = npad, es = kind == NN_KV_F32 ? 4 : 2;
            const int W = nkv * hd;
            float *kv = zalloc((size_t)ctx * W * 4);
            for (int i = 0; i < npos * W; i++) kv[i] = frand();
            uint8_t *Kc = zalloc((size_t)ctx * W * es), *Vc = zalloc((size_t)ctx * W * es);
            if (kind == NN_KV_Q8_0) nn_quant_q8_0(kv, npos, W, Kc);
            else if (kind == NN_KV_F16) nn_quant_f16(kv, 1, npos * W, (uint16_t *)Kc);
            else memcpy(Kc, kv, (size_t)npos * W * 4);
            for (int i = 0; i < npos * W; i++) kv[i] = frand();
            nn_store_v(kind, kv, npos, W, Vc, 0);
            char ps[16], name[32];
            snprintf(ps, sizeof ps, "%d", npos);
            snprintf(name, sizeof name, "store_v_%s", cname);
            line(name, ps, fnv(Vc, (size_t)ctx * W * es), fnv(Vc, (size_t)ctx * W * es));
            float *S = zalloc((size_t)NN_ATTN_SLOTS * NN_ATTN_BLOCK * (npad + hd) * 4);
            /* causal (a language model's mask) and not (BERT's: every row sees all npos positions) */
            for (int causal = 1; causal >= 0; causal--)
                for (size_t ni = 0; ni < sizeof NS / sizeof NS[0]; ni++) {
                    const int n = NS[ni];
                    float *Q = zalloc((size_t)n * nh * hd * 4), *A1 = zalloc((size_t)n * nh * hd * 4),
                          *A3 = zalloc((size_t)n * nh * hd * 4);
                    /* (the scores too: a last bit of K · q rarely shows in an output, softmax rounds it away) */
                    const size_t sb = (size_t)n * nh * npad * 4;
                    float *S1 = zalloc(sb), *S3 = zalloc(sb);
                    for (int i = 0; i < n * nh * hd; i++) Q[i] = frand();
                    struct nn_attn at = { .kv = kind, .causal = causal, .Q = Q, .n = n, .nh = nh, .group = group, .hd = hd,
                                          .Kc = Kc, .Vc = Vc, .npos = npos, .npad = npad, .scale = 0.125f, .S = S,
                                          .kq = S1, .A = A1 };
                    nn_threads(1);
                    nn_attention(&at);
                    at.A = A3;
                    at.kq = S3;
                    nn_threads(3);
                    nn_attention(&at);
                    char shape[64];
                    snprintf(shape, sizeof shape, "n%d_pos%d", n, npos);
                    snprintf(name, sizeof name, causal ? "attention_%s" : "attention_all_%s", cname);
                    line(name, shape, fnv(A1, (size_t)n * nh * hd * 4), fnv(A3, (size_t)n * nh * hd * 4));
                    snprintf(name, sizeof name, causal ? "scores_%s" : "scores_all_%s", cname);
                    line(name, shape, fnv(S1, sb), fnv(S3, sb));
                    free(Q); free(A1); free(A3); free(S1); free(S3);
                }
            free(kv); free(Kc); free(Vc); free(S);
        }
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
    free(x); free(f); free(h);
}

int main(int argc, char **argv) {
    if (nn_abi() != NN_ABI) { fprintf(stderr, "arch_check: ABI %d, header %d\n", nn_abi(), NN_ABI); return 2; }
    if (argc > 1 && !strcmp(argv[1], "--isa")) {
        printf("built 0x%x cpu 0x%x\n", nn_isa_built(), nn_isa_cpu());
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--all-f16")) { all_f16(); return bad; }
    conversions();
    special_rows();
    dequants();
    linear_cases();
    graph_ops();
    attention_cases();
    return bad;
}
