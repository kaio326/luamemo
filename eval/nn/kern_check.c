/* eval/nn/kern_check.c — nnkern.c against ggml's own code on the same bytes (plan Phases 6.6, 6.7, D17). Dev only:
 * it links a built llama.cpp (the libggml-base and libggml-cpu that llama.cpp and the GGUF runtime run), which CI
 * does not have; eval/tests/test_nn_kernels.lua checks nnkern.c against its Lua twin without it. The bit-for-bit
 * checks of the dots and the ops hold against ggml's x86-64 build for an AVX-512 CPU (llama.cpp's default build
 * there, -march=native), the arithmetic nnkern.c reproduces; another build of ggml sums in other lanes.
 *
 *   eval/nn/kern_check.sh [--fast | --asan | --plant | --portable | --avx2]     builds this with nnkern.c, runs it
 *
 * Checks, each reported as "name: N checked, M differ":
 *   f16 / bf16   every one of the 2^32 floats: nn_f32_to_f16 / nn_f32_to_bf16 against ggml's from_float, bit for bit
 *                (a NaN: both NaN), and nn_quant_f16 (F16C where built for it) against nn_f32_to_f16, bit for bit
 *                (--fast: random bit patterns at every length 1–40); nn_quant_f16f / bf16f (a batch's input as
 *                floats) against ggml's half widened by its to_float, a NaN 0x7fc00000; every one of the 2^16 halves:
 *                nn_f16_to_f32 against ggml's to_float.
 *   q8_0 / q8_k  random rows of many shapes (normal, uniform, tiny, huge, zero, ties at .5): the input conversion
 *                against ggml's from_float, byte for byte.
 *   dequant      random blocks of every weight type: against ggml's to_float, bit for bit.
 *   dot          random weights and inputs: nn_linear_* against ggml's vec_dot for the type (the x86 code llama.cpp
 *                runs: llamafile's tinyBLAS declines one input row), bit for bit (both not finite counts as agreeing,
 *                and is reported). q2_kx8, q4_kx8, iq4_nlx8, q4_0x8: 1–37 input rows (some 120–169) against ggml's
 *                repacked mul_mat on the same rows repacked as ggml repacks them (its gemm four rows at a time from
 *                ggml_quantize_mat_q8_K_4x8 / q8_0_4x8, its gemv for the rest), rows of 1–4 blocks of 256 (1–24 of
 *                32) and some longer, past nnkern's gemv chunk.
 *   attention    nn_attention against llama.cpp's attention without flash attention as a ggml graph (K·q, soft_max_ext
 *                with the causal mask or BERT's (every position seen, the padding hidden) and the scale, V^T·p over
 *                npad positions) for 1–40 rows and, without the causal mask, every position a row: every output, score
 *                and probability, F16 and F32 caches, several head sizes and contexts, positions across the 64 / 256 /
 *                ctx boundaries, the shapes where llamafile's tinyBLAS declines a batch.
 *   softmax      nn_softmax against ggml's ggml_vec_soft_max_f32 driven as ggml_compute_forward_soft_max_f32 does
 *                (scale, the row padded to npad with -inf, the max, 1/sum); swiglu against ggml_vec_swiglu_f32.
 *   fwht         nn_fwht against ggml's MUL_MAT with the Hadamard hint (q and k before a quantised K cache).
 *   layer norm   nn_layer_norm against a ggml graph of ggml_norm, ggml_mul (weight), ggml_add (bias) on random rows.
 *   gelu         nn_gelu against a ggml graph of ggml_gelu: every half in (−10, 10) as a float, and random floats
 *                (the table's rounding of the input included).
 *   rope         nn_rope_cache and nn_rope against ggml_rope_ext (NORM, NEOX) and ggml_rope_multi (IMROPE with a text's
 *                positions), whole heads and the first part of them.
 *   silu, gate   nn_silu and nn_gate against ggml_silu and ggml_mul by ggml_sigmoid.
 *   delta net    nn_conv against ggml_ssm_conv; nn_delta_gates and nn_delta against Qwen3.5's graph around
 *                ggml_gated_delta_net (the gates, the norm of q and k), outputs and state, a prompt cut in two.
 *   batch        a ggml graph's MUL_MAT of 2–31 input rows (some of 120–169, past nnkern's run of 128):
 *                nn_linear_f32x16 / f16x16 / bf16x16 (llamafile's tinyBLAS; d_out not a multiple of 4: the plain
 *                rows), Q8_0 / Q5_0 / IQ4_NL / Q4_0 (tinyBLAS_Q0: the plain rows; nnkern's row tiles below 16 rows,
 *                its outer product from 16; some rows of 25–70 blocks, past its chunk of 32), Q2_K … Q6_K and IQ4_XS
 *                (8 rows or more: ggml's tiled matmul, nn_linear_q2_kt … q6_kt, iq4_xst; fewer: the plain rows; some
 *                rows of 9–20 blocks, past nnkern's chunk of 8).
 * --plant reads one byte past a weight row, to prove the sanitizers of an --asan build run: it must crash there.
 * Exit 0 only when nothing differs.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-cpu.h"

#include "nnkern.h"   /* nnkern's functions, as nnkern.c defines them (the compiler checks both against it) */

typedef void (*linear_fn)(const void *, int, int, const void *, int, const float *, float *);
/* ggml-cpu's own, exported by libggml-cpu (not in its public headers) */
void ggml_gemv_q4_K_8x8_q8_K(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_gemm_q4_K_8x8_q8_K(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_gemv_q2_K_8x8_q8_K(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_gemm_q2_K_8x8_q8_K(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_quantize_mat_q8_K_4x8(const float *x, void *vy, int64_t k);
void ggml_gemv_iq4_nl_8x8_q8_0(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_gemm_iq4_nl_8x8_q8_0(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_gemv_q4_0_8x8_q8_0(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_gemm_q4_0_8x8_q8_0(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
void ggml_quantize_mat_q8_0_4x8(const float *x, void *vy, int64_t k);
double ggml_vec_soft_max_f32(const int n, float *y, const float *x, float max);
void ggml_vec_swiglu_f32(const int n, float *y, const float *x, const float *g);
typedef void (*dequant_fn)(const void *, int, float *);

static int failed = 0;
static void report(const char *name, long long checked, long long differ) {
    printf("%-34s %12lld checked, %lld differ\n", name, checked, differ);
    if (differ) failed = 1;
}

/* xorshift64*, seeded: the same numbers every run */
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ull; }
static float unif(void) { return (float)((rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }
static float normal(void) {
    double u = ((rnd() >> 11) + 1.0) / 9007199254740993.0, v = (rnd() >> 11) / 9007199254740992.0;
    return (float)(sqrt(-2 * log(u)) * cos(6.283185307179586 * v));
}
static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
/* the same bits, or both NaN (a NaN's payload is not compared) */
static int same_f32(float a, float b) { return f2u(a) == f2u(b) || (isnan(a) && isnan(b)); }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static int nan16(uint16_t h) { return (h & 0x7c00) == 0x7c00 && (h & 0x3ff); }
static int nanbf(uint16_t h) { return (h & 0x7f80) == 0x7f80 && (h & 0x7f); }

static void check_halves(void) {
    const struct ggml_type_traits_cpu *f16c = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    const struct ggml_type_traits_cpu *bf = ggml_get_type_traits_cpu(GGML_TYPE_BF16);
    enum { CH = 1 << 20 };
    float *x = malloc(CH * sizeof(float)), *xf = malloc(CH * sizeof(float)), *yf = malloc(CH * sizeof(float));
    uint16_t *a = malloc(CH * 2), *b = malloc(CH * 2), *q = malloc(CH * 2);
    long long d16 = 0, dq = 0, dbf = 0, d16f = 0, dbff = 0, n = 0;
    /* (f16f / bf16f — a batch's input: ggml's half widened by ggml's to_float, bit for bit; a NaN must be 0x7fc00000) */
#define SAME_F(m, g) (isnan(g) ? f2u(m) == 0x7fc00000u : f2u(m) == f2u(g))
    for (uint64_t base = 0; base < (1ull << 32); base += CH) {
        for (int i = 0; i < CH; i++) x[i] = u2f((uint32_t)(base + i));
        f16c->from_float(x, b, CH);
        nn_quant_f16(x, 1, CH, q);
        for (int i = 0; i < CH; i++) {
            a[i] = nn_f32_to_f16(x[i]);
            if (a[i] != b[i] && !(nan16(a[i]) && nan16(b[i]))) d16++;
            dq += q[i] != a[i];   /* (nn_quant_f16, F16C where the CPU has it: nn_f32_to_f16's bits, NaNs included) */
        }
        ggml_get_type_traits(GGML_TYPE_F16)->to_float(b, yf, CH);
        nn_quant_f16f(x, 1, CH, xf);
        for (int i = 0; i < CH; i++) d16f += !SAME_F(xf[i], yf[i]);
        bf->from_float(x, b, CH);
        for (int i = 0; i < CH; i++) {
            a[i] = nn_f32_to_bf16(x[i]);
            if (a[i] != b[i] && !(nanbf(a[i]) && nanbf(b[i]))) dbf++;
        }
        ggml_get_type_traits(GGML_TYPE_BF16)->to_float(b, yf, CH);
        nn_quant_bf16f(x, 1, CH, xf);
        for (int i = 0; i < CH; i++) dbff += !SAME_F(xf[i], yf[i]);
        n += CH;
    }
#undef SAME_F
    report("f16: fp32 -> fp16 (all 2^32)", n, d16);
    report("f16: nn_quant_f16 = nn_f32_to_f16 (all 2^32)", n, dq);
    report("f16f: nn_quant_f16f = ggml's fp16 widened (all 2^32)", n, d16f);
    report("bf16: fp32 -> bf16 (all 2^32)", n, dbf);
    report("bf16f: nn_quant_bf16f = ggml's bf16 widened (all 2^32)", n, dbff);
    uint16_t h[65536];
    float y[65536];
    for (int i = 0; i < 65536; i++) h[i] = (uint16_t)i;
    ggml_get_type_traits(GGML_TYPE_F16)->to_float(h, y, 65536);
    long long dd = 0;
    for (int i = 0; i < 65536; i++) {
        float o = nn_f16_to_f32(h[i]);
        if (!same_f32(o, y[i])) dd++;
    }
    report("f16: fp16 -> fp32 (all 2^16)", 65536, dd);
    free(x); free(xf); free(yf); free(a); free(b); free(q);
}

/* a row of n inputs of one of several shapes */
static void fill(float *x, int n, int shape) {
    for (int i = 0; i < n; i++) {
        switch (shape) {
        case 0: x[i] = normal(); break;
        case 1: x[i] = unif() * 1000.0f; break;
        case 2: x[i] = normal() * 1e-30f; break;                       /* subnormal scales */
        case 3: x[i] = normal() * 1e30f; break;
        case 4: x[i] = 0.0f; break;
        case 5: x[i] = (float)((int)(unif() * 127.0f)) + 0.5f; break;  /* ties for an amax of 127.5 */
        case 6: x[i] = (rnd() & 1) ? normal() : -0.0f; break;
        default: x[i] = (float)(int)(unif() * 300.0f); break;          /* integers: exact products */
        }
    }
    if (shape == 5) x[rnd() % n] = 127.5f;
}

static void check_quant(void) {
    const struct ggml_type_traits_cpu *t80 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    const struct ggml_type_traits_cpu *t8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    enum { N = 4096 };
    static float x[N];
    static uint8_t a[N / 32 * 34 + N / 256 * 292], b[sizeof a];
    long long n80 = 0, d80 = 0, n8k = 0, d8k = 0;
    for (int it = 0; it < 4000; it++) {
        int shape = it % 8;
        fill(x, N, shape);
        nn_quant_q8_0(x, 1, N, a);
        t80->from_float(x, b, N);
        n80 += N / 32;
        for (int k = 0; k < N / 32; k++) if (memcmp(a + 34 * k, b + 34 * k, 34)) d80++;
        nn_quant_q8_k(x, 1, N, a);
        memset(b, 0, sizeof b);               /* (ggml leaves an all-zero block's sums as they were) */
        t8k->from_float(x, b, N);
        n8k += N / 256;
        for (int k = 0; k < N / 256; k++) if (memcmp(a + 292 * k, b + 292 * k, 292)) d8k++;
    }
    report("q8_0: input conversion (blocks)", n80, d80);
    report("q8_k: input conversion (blocks)", n8k, d8k);
    /* nn_quant_f16 (F16C 8 at a time where the CPU has it, the rest one by one) against nn_f32_to_f16, bit for bit,
     * on random bit patterns — NaNs of every payload, infinities, subnormals, ties — at every length 1 … 40, so the
     * vector part and the rest both run (the full sweep converts all 2^32) */
    static float r[40], rf[40];
    static uint16_t hq[40];
    long long nf = 0, df = 0, dff = 0, dbf = 0;
    /* (and nn_quant_f16f / bf16f against the scalar conversions widened, a NaN as 0x7fc00000) */
#define WIDE(v) (isnan(v) ? 0x7fc00000u : f2u(v))
    for (int it = 0; it < 200000; it++) {
        const int len = 1 + it % 40;
        for (int i = 0; i < len; i++) r[i] = u2f((uint32_t)rnd());
        nn_quant_f16(r, 1, len, hq);
        for (int i = 0; i < len; i++) df += hq[i] != nn_f32_to_f16(r[i]);
        nn_quant_f16f(r, 1, len, rf);
        for (int i = 0; i < len; i++) dff += f2u(rf[i]) != WIDE(nn_f16_to_f32(nn_f32_to_f16(r[i])));
        nn_quant_bf16f(r, 1, len, rf);
        for (int i = 0; i < len; i++) dbf += f2u(rf[i]) != WIDE(u2f((uint32_t)nn_f32_to_bf16(r[i]) << 16));
        nf += len;
    }
#undef WIDE
    report("f16: nn_quant_f16 = nn_f32_to_f16 (random bits)", nf, df);
    report("f16f: nn_quant_f16f = nn_f32_to_f16 widened (random bits)", nf, dff);
    report("bf16f: nn_quant_bf16f = nn_f32_to_bf16 widened (random bits)", nf, dbf);
}

/* random weight bytes for one block of a type, with a finite fp16 scale where the type has one */
static uint16_t rnd_scale(void) {
    for (;;) {
        uint16_t h = nn_f32_to_f16(fabsf(normal()) * 0.01f + 1e-6f);
        if ((h & 0x7c00) != 0x7c00) return (rnd() & 7) ? h : (uint16_t)(h | 0x8000);
    }
}
static void rnd_block(enum ggml_type t, uint8_t *p) {
    size_t sz = ggml_type_size(t);
    for (size_t i = 0; i < sz; i++) p[i] = (uint8_t)rnd();
    uint16_t s;
    switch (t) {
    case GGML_TYPE_Q8_0: case GGML_TYPE_Q5_0: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ4_NL: case GGML_TYPE_Q4_0:
        s = rnd_scale(); memcpy(p, &s, 2); break;
    case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
        s = rnd_scale(); memcpy(p, &s, 2); s = rnd_scale(); memcpy(p + 2, &s, 2); break;
    case GGML_TYPE_Q6_K: s = rnd_scale(); memcpy(p + 208, &s, 2); break;
    case GGML_TYPE_Q3_K: s = rnd_scale(); memcpy(p + 108, &s, 2); break;
    case GGML_TYPE_Q2_K:
        s = rnd_scale(); memcpy(p + 80, &s, 2); s = rnd_scale(); memcpy(p + 82, &s, 2); break;
    case GGML_TYPE_F16: s = rnd_scale(); memcpy(p, &s, 2); break;
    case GGML_TYPE_BF16: s = nn_f32_to_bf16(normal()); memcpy(p, &s, 2); break;
    case GGML_TYPE_F32: { float f = normal(); memcpy(p, &f, 4); break; }
    default: break;
    }
}

struct wtype { enum ggml_type t; const char *name; linear_fn lin; dequant_fn deq; };
static const struct wtype TYPES[] = {
    { GGML_TYPE_F32, "f32", nn_linear_f32, NULL },
    { GGML_TYPE_F16, "f16", nn_linear_f16, nn_dequant_f16 },
    { GGML_TYPE_BF16, "bf16", nn_linear_bf16, nn_dequant_bf16 },
    { GGML_TYPE_Q8_0, "q8_0", nn_linear_q8_0, nn_dequant_q8_0 },
    { GGML_TYPE_Q5_0, "q5_0", nn_linear_q5_0, nn_dequant_q5_0 },
    { GGML_TYPE_IQ4_NL, "iq4_nl", nn_linear_iq4_nl, nn_dequant_iq4_nl },
    { GGML_TYPE_Q4_0, "q4_0", nn_linear_q4_0, nn_dequant_q4_0 },
    { GGML_TYPE_Q2_K, "q2_k", nn_linear_q2_k, nn_dequant_q2_k },
    { GGML_TYPE_Q3_K, "q3_k", nn_linear_q3_k, nn_dequant_q3_k },
    { GGML_TYPE_Q4_K, "q4_k", nn_linear_q4_k, nn_dequant_q4_k },
    { GGML_TYPE_Q5_K, "q5_k", nn_linear_q5_k, nn_dequant_q5_k },
    { GGML_TYPE_Q6_K, "q6_k", nn_linear_q6_k, nn_dequant_q6_k },
    { GGML_TYPE_IQ4_XS, "iq4_xs", nn_linear_iq4_xs, nn_dequant_iq4_xs },
};

static void check_dequant(void) {
    for (size_t ti = 1; ti < sizeof TYPES / sizeof TYPES[0]; ti++) {
        const struct wtype *w = &TYPES[ti];
        int bl = (int)ggml_blck_size(w->t);
        size_t sz = ggml_type_size(w->t);
        int nb = 16, n = nb * bl;
        uint8_t *src = malloc(nb * sz);
        float *a = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float));
        long long checked = 0, differ = 0;
        for (int it = 0; it < 2000; it++) {
            for (int k = 0; k < nb; k++) rnd_block(w->t, src + k * sz);
            w->deq(src, n, a);
            ggml_get_type_traits(w->t)->to_float(src, b, n);
            for (int i = 0; i < n; i++) if (!same_f32(a[i], b[i])) differ++;
            checked += n;
        }
        char name[64];
        snprintf(name, sizeof name, "dequant %s (values)", w->name);
        report(name, checked, differ);
        free(src); free(a); free(b);
    }
}

static void check_dots(int plant) {
    for (size_t ti = 0; ti < sizeof TYPES / sizeof TYPES[0]; ti++) {
        const struct wtype *w = &TYPES[ti];
        const struct ggml_type_traits_cpu *tc = ggml_get_type_traits_cpu(w->t);
        enum ggml_type vt = tc->vec_dot_type;
        const struct ggml_type_traits_cpu *vc = ggml_get_type_traits_cpu(vt);
        int bl = (int)ggml_blck_size(w->t);
        long long checked = 0, differ = 0, nonfinite = 0;
        double worst = 0;
        for (int it = 0; it < 3000; it++) {
            int nb = 1 + (int)(rnd() % (bl == 1 ? 300 : bl == 32 ? 40 : 8));
            /* (10 rows a type past nnkern's stack buffers — 8,192 values, 256 blocks of 32 — where each dot reads the
             * input itself: the other path, and under --asan a write past a buffer is caught) */
            if (it % 300 == 7 && bl <= 32) nb += bl == 1 ? 8192 : 256;
            int n = nb * bl;
            size_t wsz = ggml_row_size(w->t, n), xsz = ggml_row_size(vt, n);
            /* exactly the row's size: an off-by-one read is a heap overflow the sanitizer sees */
            uint8_t *W = malloc(wsz), *X = malloc(xsz);
            float *x = malloc(n * sizeof(float)), *wd = malloc(n * sizeof(float)), *xd = malloc(n * sizeof(float));
            if (bl == 1) for (int i = 0; i < n; i++) rnd_block(w->t, W + i * ggml_type_size(w->t));
            else for (int k = 0; k < nb; k++) rnd_block(w->t, W + k * ggml_type_size(w->t));
            fill(x, n, it % 8 == 4 ? 0 : it % 8);
            if (vt == GGML_TYPE_F32) memcpy(X, x, xsz); else vc->from_float(x, X, n);
            float ours, ref;
            if (plant) {                              /* the kernel reads a row one byte shorter than it needs */
                uint8_t *Ws = malloc(wsz - 1);
                memcpy(Ws, W, wsz - 1);
                w->lin(X, 1, n, Ws, 1, NULL, &ours);
                free(Ws);
            }
            w->lin(X, 1, n, W, 1, NULL, &ours);
            tc->vec_dot(n, &ref, 0, W, 0, X, 0, 1);
            /* the dot's own scale: sum |w_i x_i| on the decoded values */
            if (w->t == GGML_TYPE_F32) memcpy(wd, W, n * 4); else ggml_get_type_traits(w->t)->to_float(W, wd, n);
            if (vt == GGML_TYPE_F32) memcpy(xd, X, n * 4);
            else if (vt == GGML_TYPE_Q8_K) {          /* (input only: ggml has no to_float for it) */
                for (int k = 0; k < nb; k++) {
                    float d;
                    memcpy(&d, X + 292 * k, 4);
                    for (int i = 0; i < 256; i++) xd[256 * k + i] = d * (int8_t)X[292 * k + 4 + i];
                }
            } else ggml_get_type_traits(vt)->to_float(X, xd, n);
            double scale = 0;
            for (int i = 0; i < n; i++) scale += fabs((double)wd[i] * xd[i]);
            double err = fabs((double)ours - ref);
            /* both non-finite agree: an input block past 65504 * 127 overflows ggml's own fp16 scale to infinity (our
             * bytes are the same), and the sums of infinities are then NaN or ±inf by lane */
            if (!isfinite(ours) && !isfinite(ref)) nonfinite++;
            else if (f2u(ours) != f2u(ref)) differ++;
            if (scale > 0 && err / scale > worst) worst = err / scale;
            checked++;
            free(W); free(X); free(x); free(wd); free(xd);
        }
        char name[64];
        snprintf(name, sizeof name, "dot %s x %s (worst %.1e, %lld inf)", w->name, ggml_type_name(vt), worst, nonfinite);
        report(name, checked, differ);
    }
}

/* ggml's make_block_q4_Kx8 (repack.cpp, interleave 8): 8 Q4_K blocks (one per row) → one block_q4_Kx8 of 1152 bytes
 * (d[8], dmin[8], scales[96], qs[1024]) */
static void repack_q4_kx8(const uint8_t *in[8], uint8_t *out) {
    for (int i = 0; i < 8; i++) { memcpy(out + 2 * i, in[i], 2); memcpy(out + 16 + 2 * i, in[i] + 2, 2); }
    uint8_t *sc = out + 32, *qs = out + 128;
    for (int i = 0; i < 128; i++) memcpy(qs + 8 * i, in[i % 8] + 16 + (i / 8) * 8, 8);
    uint8_t s[8], m[8];
    for (int half = 0; half < 2; half++)
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 8; j++) {
                const uint8_t *q = in[j] + 4;
                if (half == 0) { s[j] = q[i] & 63; m[j] = q[i + 4] & 63; }
                else {
                    s[j] = (uint8_t)(((q[i] & 192) >> 2) | (q[i + 8] & 15));
                    m[j] = (uint8_t)(((q[i + 4] & 192) >> 2) | ((q[i + 8] & 240) >> 4));
                }
            }
            uint8_t *o = sc + 48 * half + 12 * i;
            for (int j = 0; j < 4; j++) {
                o[j] = (uint8_t)((s[j] & 63) + ((s[j + 4] & 48) << 2));
                o[j + 4] = (uint8_t)((m[j] & 63) + ((m[j + 4] & 48) << 2));
                o[j + 8] = (uint8_t)((s[j + 4] & 15) + ((m[j + 4] & 15) << 4));
            }
        }
}

/* ggml's make_block_q2_Kx8 (repack.cpp, interleave 8): 8 Q2_K blocks (one per row) → one block_q2_Kx8 of 672 bytes
 * (d[8], dmin[8], scales[128], qs[512]) */
static void repack_q2_kx8(const uint8_t *in[8], uint8_t *out) {
    for (int i = 0; i < 8; i++) { memcpy(out + 2 * i, in[i] + 80, 2); memcpy(out + 16 + 2 * i, in[i] + 82, 2); }
    uint8_t *sc = out + 32, *qs = out + 160;
    for (int i = 0; i < 64; i++) memcpy(qs + 8 * i, in[i % 8] + 16 + (i / 8) * 8, 8);
    for (int i = 0; i < 128; i++) sc[i] = in[(i % 16) / 2][(i / 16) * 2 + i % 2];
}

/* ggml's make_block_iq4_nlx8 (repack.cpp, interleave 8): 8 IQ4_NL blocks (one per row) → one block_iq4_nlx8 of 144
 * bytes (d[8], qs[128]: 16 runs of 8 bytes, run i row i % 8's bytes 8·(i / 8) …) */
static void repack_iq4_nlx8(const uint8_t *in[8], uint8_t *out) {
    for (int i = 0; i < 8; i++) memcpy(out + 2 * i, in[i], 2);
    for (int i = 0; i < 16; i++) memcpy(out + 16 + 8 * i, in[i % 8] + 2 + (i / 8) * 8, 8);
}
/* ggml's make_block_q4_0x8 (interleave 8): IQ4_NL's layout, every byte of the nibbles ^ 0x88 (its gemv / gemm
 * sign-extend the stored nibble, which is then nibble − 8) */
static void repack_q4_0x8(const uint8_t *in[8], uint8_t *out) {
    repack_iq4_nlx8(in, out);
    for (int i = 16; i < 144; i++) out[i] ^= 0x88;
}

/* the repacked types: the weight type, its block's values and bytes, the repacked group's bytes, ggml's repacking
 * and its gemm / gemv, ours; the input type (its block's bytes, ours and ggml's conversions: by row, and four rows at
 * a time for the gemm) */
struct kx8 {
    const char *name; enum ggml_type t; int bl; size_t wb, rb;
    void (*repack)(const uint8_t *in[8], uint8_t *out);
    void (*gemm)(int, float *, size_t, const void *, const void *, int, int);
    void (*gemv)(int, float *, size_t, const void *, const void *, int, int);
    linear_fn ours;
    enum ggml_type vt; size_t xb;
    void (*quant)(const float *, int, int, uint8_t *);
    void (*quant4)(const float *, void *, int64_t);
};
static const struct kx8 KX8[] = {
    { "q2_kx8", GGML_TYPE_Q2_K, 256, 84, 672, repack_q2_kx8, ggml_gemm_q2_K_8x8_q8_K, ggml_gemv_q2_K_8x8_q8_K,
      nn_linear_q2_kx8, GGML_TYPE_Q8_K, 292, nn_quant_q8_k, ggml_quantize_mat_q8_K_4x8 },
    { "q4_kx8", GGML_TYPE_Q4_K, 256, 144, 1152, repack_q4_kx8, ggml_gemm_q4_K_8x8_q8_K, ggml_gemv_q4_K_8x8_q8_K,
      nn_linear_q4_kx8, GGML_TYPE_Q8_K, 292, nn_quant_q8_k, ggml_quantize_mat_q8_K_4x8 },
    { "iq4_nlx8", GGML_TYPE_IQ4_NL, 32, 18, 144, repack_iq4_nlx8, ggml_gemm_iq4_nl_8x8_q8_0, ggml_gemv_iq4_nl_8x8_q8_0,
      nn_linear_iq4_nlx8, GGML_TYPE_Q8_0, 34, nn_quant_q8_0, ggml_quantize_mat_q8_0_4x8 },
    { "q4_0x8", GGML_TYPE_Q4_0, 32, 18, 144, repack_q4_0x8, ggml_gemm_q4_0_8x8_q8_0, ggml_gemv_q4_0_8x8_q8_0,
      nn_linear_q4_0x8, GGML_TYPE_Q8_0, 34, nn_quant_q8_0, ggml_quantize_mat_q8_0_4x8 },
};

/* nn_linear_<repacked type> on `rows` input rows (converted by ours) against what ggml's repacked mul_mat (repack.cpp,
 * forward_mul_mat / _one_chunk) runs on them: the first rows − rows % 4 converted four at a time by
 * ggml_quantize_mat_q8_K_4x8 / _q8_0_4x8 (four rows' worth: block_q8_Kx4 d[4], qs[1024], bsums[64] — 1168 bytes;
 * block_q8_0x4 d[4], qs[128] — 136) and computed by the type's gemm, the rest converted by from_float and computed by
 * its gemv. Rows up to 37 reach the gemm's sixteen-row loop and its four-row one; d_out up to 48 its sixteen-column
 * and eight-column ones. Some inputs plant +a and −a as a block's largest (−a first), where Q8_K's 4x8 conversion
 * picks the other sign than the row one: counted, to show the case was reached. */
static void check_kx8(const struct kx8 *k8) {
    long long checked = 0, differ = 0, nonfinite = 0, gemm = 0, flipped = 0;
    const struct ggml_type_traits_cpu *vc = ggml_get_type_traits_cpu(k8->vt);
    const size_t wb = k8->wb, rb = k8->rb, xb = k8->xb;
    const int bl = k8->bl;
    for (int it = 0; it < 2000; it++) {
        /* (some rows past the gemv's chunk: 16 blocks of 256, GEMV8_CHUNK; 32 of 32, Q0X8_CHUNK) */
        int nb = it % 50 == 3 ? (bl == 256 ? 17 + (int)(rnd() % 20) : 33 + (int)(rnd() % 40))
                              : 1 + (int)(rnd() % (bl == 256 ? 4 : 24)),
            n = nb * bl;
        int d_out = 8 * (1 + (int)(rnd() % 6));
        /* (some batches past the gemm tile's run of 128 rows, OP_RB) */
        int rows = it % 4 == 0 ? 1 + (int)(rnd() % 3) : it % 25 == 2 ? 120 + (int)(rnd() % 50) : 1 + (int)(rnd() % 37),
            fours = rows - rows % 4;
        uint8_t *W = malloc((size_t)d_out * nb * wb), *R = malloc((size_t)d_out / 8 * nb * rb);
        uint8_t *X = malloc((size_t)rows * nb * xb), *Y = malloc((size_t)rows * nb * xb);
        float *x = malloc((size_t)rows * n * sizeof(float));
        float *ours = malloc((size_t)rows * d_out * sizeof(float)), *ref = malloc((size_t)rows * d_out * sizeof(float));
        for (int k = 0; k < d_out * nb; k++) rnd_block(k8->t, W + wb * k);
        for (int g = 0; g < d_out / 8; g++)
            for (int b = 0; b < nb; b++) {
                const uint8_t *in[8];
                for (int i = 0; i < 8; i++) in[i] = W + ((size_t)(8 * g + i) * nb + b) * wb;
                k8->repack(in, R + ((size_t)g * nb + b) * rb);
            }
        const int shape = it % 8 == 4 ? 0 : it % 8, ties = it % 3 == 1 && shape != 4;
        for (int r = 0; r < rows; r++) {
            float *xr = x + (size_t)r * n;
            fill(xr, n, shape);
            if (ties)
                for (int b = 0; b < nb; b++) {
                    float a = 0.0f;
                    for (int i = 0; i < bl; i++) a = fmaxf(a, fabsf(xr[bl * b + i]));
                    int i1 = (int)(rnd() % (bl / 2)), i2 = bl / 2 + (int)(rnd() % (bl / 2));
                    xr[bl * b + i1] = -2.0f * a - 1.0f; xr[bl * b + i2] = 2.0f * a + 1.0f;
                }
        }
        k8->quant(x, rows, n, X);
        k8->ours(X, rows, n, W, d_out, NULL, ours);
        for (int r = 0; r < fours; r += 4) k8->quant4(x + (size_t)r * n, Y + (size_t)r * nb * xb, n);
        for (int r = fours; r < rows; r++) vc->from_float(x + (size_t)r * n, Y + (size_t)r * nb * xb, n);
        if (fours) k8->gemm(n, ref, (size_t)d_out, R, Y, fours, d_out);
        for (int r = fours; r < rows; r++)
            k8->gemv(n, ref + (size_t)r * d_out, (size_t)d_out, R, Y + (size_t)r * nb * xb, 1, d_out);
        if (k8->vt == GGML_TYPE_Q8_K)
            for (int r = 0; r < fours; r++)
                for (int b = 0; b < nb; b++) {
                    float dm, dr;
                    memcpy(&dm, Y + ((size_t)(r / 4) * nb + b) * 4 * xb + 4 * (r % 4), 4);
                    memcpy(&dr, X + ((size_t)r * nb + b) * xb, 4);
                    flipped += dm == -dr && dm != 0.0f;
                }
        for (int j = 0; j < rows * d_out; j++) {
            if (!isfinite(ours[j]) && !isfinite(ref[j])) nonfinite++;
            else if (f2u(ours[j]) != f2u(ref[j])) differ++;
            checked++;
        }
        gemm += (long long)fours * d_out;
        free(W); free(R); free(X); free(Y); free(x); free(ours); free(ref);
    }
    char name[112];
    snprintf(name, sizeof name, "dot %s x %s (%lld by the gemm, %lld sign-flipped blocks, %lld inf)", k8->name,
             ggml_type_name(k8->vt), gemm, flipped, nonfinite);
    report(name, checked, differ);
}

/* ggml's softmax of s[0..n) padded to npad, into dp: the steps ggml_compute_forward_soft_max_f32 takes around
 * ggml_vec_soft_max_f32 (scale, then the mask; the max; the sum; 1/sum as a float); wp: npad floats of scratch */
static void softmax_ref(const float *s, int n, int npad, float scale, float *wp, float *dp) {
    for (int i = 0; i < npad; i++) wp[i] = i < n ? s[i] * scale + 0.0f : -INFINITY;
    float max = -INFINITY;
    for (int i = 0; i < npad; i++) if (wp[i] > max) max = wp[i];
    double sum = ggml_vec_soft_max_f32(npad, dp, wp, max);
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < npad; i++) dp[i] *= inv;
}

/* nn_softmax against softmax_ref; nn_swiglu against ggml_vec_swiglu_f32 */
static void check_ops(void) {
    long long ns = 0, ds = 0, nw = 0, dw = 0;
    for (int it = 0; it < 3000; it++) {
        int n = 1 + (int)(rnd() % 600), npad = it % 3 ? (n + 255) / 256 * 256 : n + (int)(rnd() % 40);
        float scale = it % 2 ? 0.125f : 1.0f / sqrtf((float)(1 + rnd() % 128));
        float *s = malloc(npad * sizeof(float)), *wp = malloc(npad * sizeof(float)), *dp = malloc(npad * sizeof(float));
        for (int i = 0; i < n; i++) s[i] = normal() * (float)(1 + it % 40);
        softmax_ref(s, n, npad, scale, wp, dp);
        nn_softmax(s, n, npad, scale);
        for (int i = 0; i < n; i++) { if (f2u(s[i]) != f2u(dp[i])) ds++; ns++; }
        free(s); free(wp); free(dp);

        /* (every 4th: several rows, which the pool splits by row, with 1–3 threads) */
        const int m = 1 + (int)(rnd() % 2000), r = it % 4 ? 1 : 2 + it % 7, mr = m * r;
        float *g = malloc(mr * sizeof(float)), *u = malloc(mr * sizeof(float)), *a = malloc(mr * sizeof(float)),
              *b = malloc(mr * sizeof(float));
        for (int i = 0; i < mr; i++) { g[i] = normal() * (float)(1 + it % 30); u[i] = normal(); }
        if (it % 50 == 0) g[rnd() % mr] = (rnd() & 1) ? 120.0f : -120.0f;                /* exp's flush to 0 / inf */
        nn_threads(1 + it % 3);
        nn_swiglu(g, u, r, m, a);
        nn_threads(1);
        for (int k = 0; k < r; k++) ggml_vec_swiglu_f32(m, b + (size_t)k * m, g + (size_t)k * m, u + (size_t)k * m);
        for (int i = 0; i < mr; i++) { if (f2u(a[i]) != f2u(b[i])) dw++; nw++; }
        free(g); free(u); free(a); free(b);
    }
    /* a NaN gate and an infinite score in the 16-wide parts: a NaN through v_expf (never cast to an int there:
     * --asan's float-cast-overflow sees it if it is), compared NaN to NaN */
    {
        float g[32], u[32], a[32], b[32], s[32], wp[32], dp[32];
        for (int i = 0; i < 32; i++) { g[i] = normal(); u[i] = normal(); s[i] = normal(); }
        g[3] = NAN;
        nn_swiglu(g, u, 1, 32, a);
        ggml_vec_swiglu_f32(32, b, g, u);
        for (int i = 0; i < 32; i++) { if (!same_f32(a[i], b[i])) dw++; nw++; }
        s[5] = INFINITY;
        softmax_ref(s, 32, 32, 1.0f, wp, dp);
        nn_softmax(s, 32, 32, 1.0f);
        for (int i = 0; i < 32; i++) { if (!same_f32(s[i], dp[i])) ds++; ns++; }
    }
    report("softmax (values)", ns, ds);
    report("swiglu (values)", nw, dw);
}

/* ggml's own ops, computed by a one-thread graph on a fresh context */
static struct ggml_context *op_ctx(size_t bytes) {
    struct ggml_init_params ip = { bytes, NULL, false };
    struct ggml_context *c = ggml_init(ip);
    if (!c) { fprintf(stderr, "ggml_init failed\n"); exit(2); }
    return c;
}
/* y and everything it depends on, computed by ggml on one thread; returns y */
static struct ggml_tensor *compute(struct ggml_context *c, struct ggml_tensor *y) {
    struct ggml_cgraph *gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(c, gf, 1);
    return y;
}

/* nn_fwht against ggml's own op: llama_mul_mat_hadamard's graph (llama-impl.h) — a MUL_MAT by the n × n matrix with
 * the Hadamard hint, which ggml-cpu computes as a fast transform and never reads the matrix. n 64 (llama.cpp's
 * smallest rotation) to 512, and 1 to 32 below ggml's vector width; rows of 1–9 runs, 1–40 rows, 1–3 threads; values of
 * mixed sizes, zeros of both signs, and now and then an infinity (inf − inf: a NaN, compared as one). */
static void check_fwht(void) {
    long long nv = 0, dv = 0;
    for (int it = 0; it < 2000; it++) {
        const int n = it % 4 ? 64 << (it % 4 - 1) << (it % 8 / 4) : 1 << (it / 4 % 6);
        const int runs = 1 + (int)(rnd() % 9), rows = 1 + (int)(rnd() % 40), all = n * runs * rows;
        struct ggml_context *g = op_ctx((size_t)4 * (2 * (size_t)all + (size_t)n * n) + (1 << 20));
        struct ggml_tensor *rot = ggml_new_tensor_2d(g, GGML_TYPE_F32, n, n);
        struct ggml_tensor *x = ggml_new_tensor_2d(g, GGML_TYPE_F32, n, runs * rows);
        float *a = malloc(sizeof(float) * all), *xd = (float *)x->data;
        memset(rot->data, 0, sizeof(float) * n * n);
        for (int i = 0; i < all; i++) xd[i] = rnd() % 16 ? normal() * (float)(1 + i % 50) : (rnd() & 1 ? 0.0f : -0.0f);
        if (it % 100 == 0) xd[rnd() % all] = INFINITY;
        memcpy(a, xd, sizeof(float) * all);
        struct ggml_tensor *y = ggml_mul_mat(g, rot, x);
        ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
        compute(g, y);
        nn_threads(1 + it % 3);
        nn_fwht(a, rows, n * runs, n);
        for (int i = 0; i < all; i++) { if (!same_f32(a[i], ((float *)y->data)[i])) dv++; nv++; }
        free(a);
        ggml_free(g);
    }
    nn_threads(1);
    report("fwht (values)", nv, dv);
}

/* nn_attention against llama.cpp's attention without flash attention (llama-graph.cpp's build_attn_mha) as a ggml
 * graph, for n rows at once (the last n of npos positions; n = 1 is the generation step): q is the rows' Qcur
 * [hd][nh][n] permuted to [hd][n][nh] (a view, not contiguous, as llama.cpp's), kq = mul_mat(K viewed as npad rows, q)
 * — head i reads kv head i / group, mul_mat's broadcast — soft_max_ext(kq, the mask: causal, row t sees positions
 * below npos − n + t + 1, −inf past them; or not (BERT's), every row the npos positions and −inf only on the padding
 * past them; the scale), kqv = mul_mat(V^T viewed as npad columns, kq). ggml holds K as
 * [nkv][ctx][hd] and V transposed, [nkv][hd][ctx]; ours K position by position, [ctx][nkv][hd] (llama.cpp's own K
 * cache), and V transposed in blocks of NN_KV_BLOCK positions (nnkern.h: the same values as ggml's V, at the block
 * index). Every output, every score and every probability, bit for bit, on each kind of cache (NN_KV_*: F32; F16; K
 * Q8_0 with V F16, both sides' K quantised by their own quantiser as llama.cpp's set_rows and llama.lua write it); hd
 * 64, 128, 80, 72 (not a multiple of 16), 18 (not of 4: tinyBLAS declines V·p) and 32 (MiniLM's), for a Q8_0 K
 * multiples of 32: 32, 64, 96, 128, 192 and 256; ctx 600, 512, 302, 300 and 50 (npad not a multiple
 * of 64, and at 302 and 50 not of 4: tinyBLAS declines K·q, and at 302 the F32 step's last 2 positions — ggml's fused
 * tail — lie in V's second block); npos across 64, 256, 512 (V's blocks) and ctx; n 1, 2, 5, 16, 17,
 * 33 and 40 (blocks of NN_ATTN_BLOCK rows, whole and not), and without the causal mask also n = npos (every position
 * a row: BERT's one text, up to 600 rows); threads 1 to 3. The cache past npos holds values too:
 * ggml reads them (masked), ours must not need them. */
struct attn {
    int kind, hd, ctx, group, nkv, nh;
    struct ggml_context *c;
    struct ggml_tensor *K, *V;   /* ggml's cache */
    uint8_t *Kc, *Vc;            /* ours, the same values */
};
struct count { long long n, differ; };

/* a cache of random values, in ggml's layout and in ours */
static struct attn attn_cache(int kind, int hd, int ctx, int group) {
    struct attn a = { kind, hd, ctx, group, 2, 2 * group, NULL, NULL, NULL, NULL, NULL };
    const int nkv = a.nkv, f16 = kind != NN_KV_F32, q8 = kind == NN_KV_Q8_0;   /* (f16: V's halves) */
    const enum ggml_type t = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    a.c = op_ctx((size_t)2 * nkv * ctx * hd * 4 + (1 << 20));
    a.K = ggml_new_tensor_3d(a.c, q8 ? GGML_TYPE_Q8_0 : t, hd, ctx, nkv);
    a.V = ggml_new_tensor_3d(a.c, t, ctx, hd, nkv);
    const size_t w = f16 ? 2 : 4, nval = (size_t)nkv * ctx * hd;
    const size_t nvb = (size_t)nkv * hd * ((ctx + NN_KV_BLOCK - 1) / NN_KV_BLOCK) * NN_KV_BLOCK;
    a.Kc = malloc(q8 ? nval / 32 * 34 : w * nval);
    a.Vc = malloc(w * nvb);
    float *kg = malloc(4 * nval), *ko = malloc(4 * nval);   /* (K as floats, in ggml's order and ours) */
    for (int h = 0; h < nkv; h++)
        for (int j = 0; j < ctx; j++)
            for (int d = 0; d < hd; d++) {
                const float kv = normal(), vv = normal();
                const size_t gv = ((size_t)h * hd + d) * ctx + j;
                const size_t ov = ((size_t)(j / NN_KV_BLOCK) * nkv * hd + (size_t)h * hd + d) * NN_KV_BLOCK
                                + (size_t)(j % NN_KV_BLOCK);
                kg[((size_t)h * ctx + j) * hd + d] = kv;
                ko[((size_t)j * nkv + h) * hd + d] = kv;
                if (f16) {
                    const uint16_t vh = nn_f32_to_f16(vv);
                    ((uint16_t *)a.V->data)[gv] = vh; memcpy(a.Vc + 2 * ov, &vh, 2);
                } else {
                    ((float *)a.V->data)[gv] = vv; memcpy(a.Vc + 4 * ov, &vv, 4);
                }
            }
    if (q8) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(kg, a.K->data, (int64_t)nval);
        nn_quant_q8_0(ko, ctx, nkv * hd, a.Kc);
    } else if (f16) {
        ggml_get_type_traits_cpu(GGML_TYPE_F16)->from_float(kg, a.K->data, (int64_t)nval);
        nn_quant_f16(ko, ctx, nkv * hd, (uint16_t *)(void *)a.Kc);
    } else { memcpy(a.K->data, kg, 4 * nval); memcpy(a.Kc, ko, 4 * nval); }
    free(kg); free(ko);
    return a;
}

/* the positions row r of n sees: the causal mask's, or all npos (only the padding hidden) */
static int attn_sees(int causal, int npos, int n, int r) { return causal ? npos - n + r + 1 : npos; }

/* llama.cpp's graph on the rows q (made here), computed: the scores, the probabilities, the outputs */
struct attn_ref { const float *q; struct ggml_tensor *kq, *kp, *kqv; };
static struct attn_ref attn_ggml(struct ggml_context *g, const struct attn *a, int causal, int n, int npos, int npad,
                                 float scale) {
    const int hd = a->hd, nh = a->nh;
    struct ggml_tensor *qc = ggml_new_tensor_3d(g, GGML_TYPE_F32, hd, nh, n);
    for (int i = 0; i < hd * nh * n; i++) ((float *)qc->data)[i] = normal() * (float)(1 + i % 3);
    struct ggml_tensor *q = ggml_permute(g, qc, 0, 2, 1, 3);
    struct ggml_tensor *mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, npad, n);
    for (int r = 0; r < n; r++)
        for (int j = 0; j < npad; j++)
            ((float *)mask->data)[(size_t)r * npad + j] = j < attn_sees(causal, npos, n, r) ? 0.0f : -INFINITY;
    struct ggml_tensor *k3 = ggml_view_3d(g, a->K, hd, npad, a->nkv, a->K->nb[1], a->K->nb[2], 0);
    struct ggml_tensor *v3 = ggml_view_3d(g, a->V, npad, hd, a->nkv, a->V->nb[1], a->V->nb[2], 0);
    struct attn_ref ref = { (const float *)qc->data, NULL, NULL, NULL };
    ref.kq = ggml_mul_mat(g, k3, q);
    ref.kp = ggml_soft_max_ext(g, ref.kq, mask, scale, 0.0f);
    ref.kqv = compute(g, ggml_mul_mat(g, v3, ref.kp));
    return ref;
}

/* n floats against ggml's, bit for bit */
static void count_row(struct count *c, const float *ours, const struct ggml_tensor *t, size_t row, size_t width, int n) {
    const float *theirs = (const float *)t->data + row * width;
    for (int i = 0; i < n; i++) if (f2u(ours[i]) != f2u(theirs[i])) c->differ++;
    c->n += n;
}

static void check_attention(void) {
    const int hds[2][6] = { { 64, 128, 80, 72, 18, 32 }, { 64, 32, 96, 128, 256, 192 } };   /* (the second: K Q8_0) */
    const int ctxs[] = { 600, 512, 302, 300, 50 }, rows[] = { 1, 2, 5, 16, 17, 33, 40 };
    const char *names[3] = { "f32", "f16", "K q8_0" };
    const int nposs[] = { 1, 2, 15, 50, 63, 64, 65, 127, 128, 200, 255, 256, 257, 299, 300, 301, 302, 383, 511, 512,
                          513, 600 };
    int runs = 0;
    for (int kind = NN_KV_F32; kind <= NN_KV_Q8_0; kind++) {
        struct count outputs = { 0, 0 }, scores = { 0, 0 }, probs = { 0, 0 };
        for (int hi = 0; hi < (int)(sizeof hds[0] / sizeof hds[0][0]); hi++)
            for (int ci = 0; ci < (int)(sizeof ctxs / sizeof ctxs[0]); ci++) {
                const int hd = hds[kind == NN_KV_Q8_0][hi], ctx = ctxs[ci];
                struct attn a = attn_cache(kind, hd, ctx, 1 + (hi + ci) % 3);
                const int nh = a.nh;
                const float scale = 1.0f / sqrtf((float)hd);
                const int nmax = ctx;   /* (non-causal: n = npos, up to ctx rows) */
                float *S = malloc(sizeof(float) * NN_ATTN_SLOTS * NN_ATTN_BLOCK * (size_t)(ctx + hd));
                float *A = malloc(sizeof(float) * (size_t)nmax * nh * hd);
                float *kqo = malloc(sizeof(float) * (size_t)nmax * nh * ctx), *kpo = malloc(sizeof(float) * (size_t)nmax * nh * ctx);
                const int nrows = (int)(sizeof rows / sizeof rows[0]), np = (int)(sizeof nposs / sizeof nposs[0]);
                for (int cp = 0; cp < 2 * np; cp++)   /* (every npos with the causal mask, then every npos without) */
                    for (int ri = 0; ri <= nrows; ri++) {
                        const int causal = cp < np, pi = cp % np;
                        /* (ri = nrows: n = npos, every position a row — BERT's one text without a cache; non-causal only) */
                        if (ri == nrows && causal) continue;
                        const int npos = nposs[pi], n = ri == nrows ? npos : rows[ri];
                        if (npos > ctx || n > npos) continue;
                        int npad = (npos + 255) / 256 * 256;
                        if (npad > ctx) npad = ctx;
                        struct ggml_context *g = op_ctx((size_t)4 * (3 * (size_t)n * nh * npad + (size_t)n * npad
                                                                     + 3 * (size_t)n * nh * hd) + ((size_t)4 << 20));
                        const struct attn_ref ref = attn_ggml(g, &a, causal, n, npos, npad, scale);
                        nn_threads(1 + runs++ % 3);
                        nn_attention(&(struct nn_attn){
                            .kv = kind, .causal = causal, .Q = ref.q, .n = n, .nh = nh, .group = a.group, .hd = hd, .Kc = a.Kc,
                            .Vc = a.Vc, .npos = npos, .npad = npad, .scale = scale, .S = S, .kq = kqo, .kp = kpo, .A = A });
                        for (int r = 0; r < n; r++)
                            for (int i = 0; i < nh; i++) {
                                const size_t ours = (size_t)r * nh + i, theirs = (size_t)i * n + r;   /* (row, head) */
                                const int sees = attn_sees(causal, npos, n, r);
                                count_row(&outputs, A + ours * hd, ref.kqv, theirs, hd, hd);
                                count_row(&scores, kqo + ours * npad, ref.kq, theirs, npad, sees);
                                count_row(&probs, kpo + ours * npad, ref.kp, theirs, npad, sees);
                            }
                        ggml_free(g);
                    }
                nn_threads(1);
                free(a.Kc); free(a.Vc); free(S); free(A); free(kqo); free(kpo);
                ggml_free(a.c);
            }
        char what[64];
        snprintf(what, sizeof what, "attention %s (outputs)", names[kind]); report(what, outputs.n, outputs.differ);
        snprintf(what, sizeof what, "attention %s (scores)", names[kind]); report(what, scores.n, scores.differ);
        snprintf(what, sizeof what, "attention %s (probabilities)", names[kind]); report(what, probs.n, probs.differ);
    }
}

/* a batch (≥ 2 input rows) of F32 / F16 / BF16 with d_out a multiple of 4: ggml's MUL_MAT op (llamafile's tinyBLAS)
 * against nn_quant_* (f16f / bf16f) + nn_linear_*x16, any d_in; with d_out not a multiple of 4 (tinyBLAS declines)
 * against the row-by-row nn_quant_f16 / bf16 + nn_linear_* */
static void check_batch(void) {
    const enum ggml_type types[3] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    const char *names[3] = { "batch f32x16 (values)", "batch f16x16 (values)", "batch bf16x16 (values)" };
    const char *plain[3] = { "batch f32, d_out % 4 != 0 (values)", "batch f16, d_out % 4 != 0 (values)",
                             "batch bf16, d_out % 4 != 0 (values)" };
    for (int t = 0; t < 3; t++) {
        long long nv = 0, dv = 0, np = 0, dp = 0;
        for (int it = 0; it < 160; it++) {
            const int k = 1 + (int)(rnd() % 700), n = 2 + (int)(rnd() % 30);
            const int m = it % 4 ? 4 * (1 + (int)(rnd() % 12)) : 4 * (int)(rnd() % 10) + 1 + (int)(rnd() % 3);
            const int batch = m % 4 == 0;
            struct ggml_context *c = op_ctx((size_t)(k * m + k * n + m * n) * 8 + 4 * 1024 * 1024);
            struct ggml_tensor *w = ggml_new_tensor_2d(c, types[t], k, m), *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n);
            float *wf = malloc((size_t)k * m * sizeof(float)), *xf = (float *)x->data;
            for (int i = 0; i < k * m; i++) wf[i] = normal() * (float)(1 + it % 7);
            for (int i = 0; i < k * n; i++) xf[i] = normal();
            if (t == 0) memcpy(w->data, wf, (size_t)k * m * 4);
            else if (t == 1) nn_quant_f16(wf, m, k, w->data);
            else nn_quant_bf16(wf, m, k, w->data);
            struct ggml_tensor *y = compute(c, ggml_mul_mat(c, w, x));
            float *mine = malloc((size_t)m * n * sizeof(float));
            void *xq = malloc((size_t)k * n * 4);   /* (a batch's input as floats: f16f / bf16f) */
            if (t == 0) (batch ? nn_linear_f32x16 : nn_linear_f32)(xf, n, k, w->data, m, NULL, mine);
            else if (t == 1) {
                if (batch) { nn_quant_f16f(xf, n, k, xq); nn_linear_f16x16(xq, n, k, w->data, m, NULL, mine); }
                else { nn_quant_f16(xf, n, k, xq); nn_linear_f16(xq, n, k, w->data, m, NULL, mine); }
            } else {
                if (batch) { nn_quant_bf16f(xf, n, k, xq); nn_linear_bf16x16(xq, n, k, w->data, m, NULL, mine); }
                else { nn_quant_bf16(xf, n, k, xq); nn_linear_bf16(xq, n, k, w->data, m, NULL, mine); }
            }
            for (int i = 0; i < m * n; i++) {
                const int d = f2u(mine[i]) != f2u(((float *)y->data)[i]);
                if (batch) { dv += d; nv++; } else { dp += d; np++; }
            }
            free(wf); free(mine); free(xq);
            ggml_free(c);
        }
        report(names[t], nv, dv);
        report(plain[t], np, dp);
    }
    /* Q8_0, Q5_0, IQ4_NL and Q4_0 (not repacked: a plain context) batches (tinyBLAS_Q0_AVX, any d_out): the
     * row-by-row dots. Q2_K … Q6_K and IQ4_XS batches (Q2_K and Q4_K not repacked: a plain context): below 8 input
     * rows ggml's vec_dot (the row-by-row dots), from 8 its tiled matmul (q2_kt … q6_kt, iq4_xst) */
    enum { NQ = 10, NQ0 = 4 };   /* (the first NQ0: blocks of 32, Q8_0 input) */
    const enum ggml_type qt[NQ] = { GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0, GGML_TYPE_Q2_K,
                                    GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS };
    const char *qn[NQ] = { "batch q8_0 (values)", "batch q5_0 (values)", "batch iq4_nl (values)",
                           "batch q4_0 (values)", "batch q2_k, 8 rows or more: q2_kt (values)",
                           "batch q3_k, 8 rows or more: q3_kt (values)", "batch q4_k, 8 rows or more: q4_kt (values)",
                           "batch q5_k, 8 rows or more: q5_kt (values)", "batch q6_k, 8 rows or more: q6_kt (values)",
                           "batch iq4_xs, 8 rows or more: iq4_xst (values)" };
    const char *qs[NQ] = { NULL, NULL, NULL, NULL, "batch q2_k, 2-7 rows (values)", "batch q3_k, 2-7 rows (values)",
                           "batch q4_k, 2-7 rows (values)", "batch q5_k, 2-7 rows (values)",
                           "batch q6_k, 2-7 rows (values)", "batch iq4_xs, 2-7 rows (values)" };
    void (*ql[NQ])(const void *, int, int, const void *, int, const float *, float *) =
        { nn_linear_q8_0, nn_linear_q5_0, nn_linear_iq4_nl, nn_linear_q4_0, nn_linear_q2_k, nn_linear_q3_k,
          nn_linear_q4_k, nn_linear_q5_k, nn_linear_q6_k, nn_linear_iq4_xs };
    void (*qtl[NQ])(const void *, int, int, const void *, int, const float *, float *) =
        { nn_linear_q8_0, nn_linear_q5_0, nn_linear_iq4_nl, nn_linear_q4_0, nn_linear_q2_kt, nn_linear_q3_kt,
          nn_linear_q4_kt, nn_linear_q5_kt, nn_linear_q6_kt, nn_linear_iq4_xst };
    for (int t = 0; t < NQ; t++) {
        long long nv = 0, dv = 0, ns = 0, ds = 0;
        const int q0 = t < NQ0, bl = q0 ? 32 : 256;   /* (q0: blocks of 32; else a K-quant) */
        const size_t bb = ggml_type_size(qt[t]), xb = q0 ? 34 : 292;
        for (int it = 0; it < 120; it++) {
            /* (the outer-product tiles: some rows past a chunk — 8 blocks of Q8_K, 32 of Q8_0 — and some batches
             * past a run of OP_RB = 128 rows) */
            const int k = bl * (1 + (int)(rnd() % (it % 4 == 1 ? (q0 ? 70 : 20) : (q0 ? 24 : 8)))),
                      m = 1 + (int)(rnd() % 40), n = it % 6 == 2 ? 120 + (int)(rnd() % 50) : 2 + (int)(rnd() % 30);
            const size_t wrow = (size_t)(k / bl) * bb;
            struct ggml_context *c = op_ctx(wrow * m + (size_t)k * n * 4 + (size_t)m * n * 4 + 4 * 1024 * 1024);
            struct ggml_tensor *w = ggml_new_tensor_2d(c, qt[t], k, m), *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n);
            uint8_t *wb = (uint8_t *)w->data;
            float *xf = (float *)x->data;
            for (int b = 0; b < m * k / bl; b++) rnd_block(qt[t], wb + (size_t)b * bb);
            for (int i = 0; i < k * n; i++) xf[i] = normal();
            struct ggml_tensor *y = compute(c, ggml_mul_mat(c, w, x));
            uint8_t *xq = malloc((size_t)(k / bl) * xb * n);
            float *mine = malloc((size_t)m * n * sizeof(float));
            (q0 ? nn_quant_q8_0 : nn_quant_q8_k)(xf, n, k, xq);
            const int tiled = !q0 && n >= 8;
            (tiled || q0 ? qtl[t] : ql[t])(xq, n, k, wb, m, NULL, mine);
            for (int i = 0; i < m * n; i++) {
                const int d = f2u(mine[i]) != f2u(((float *)y->data)[i]);
                if (q0 || tiled) { dv += d; nv++; } else { ds += d; ns++; }
            }
            free(xq); free(mine);
            ggml_free(c);
        }
        report(qn[t], nv, dv);
        if (qs[t]) report(qs[t], ns, ds);
    }
}

static void check_bert_ops(void) {
    long long nl = 0, dl = 0;
    for (int it = 0; it < 400; it++) {
        const int n = 1 + (int)(rnd() % 1600);
        const float eps = it % 2 ? 1e-12f : 1e-5f;
        struct ggml_context *c = op_ctx((size_t)n * 4 * 8 + 1024 * 1024);
        struct ggml_tensor *x = ggml_new_tensor_1d(c, GGML_TYPE_F32, n), *w = ggml_new_tensor_1d(c, GGML_TYPE_F32, n),
                           *b = ggml_new_tensor_1d(c, GGML_TYPE_F32, n);
        float *xf = (float *)x->data, *wf = (float *)w->data, *bf = (float *)b->data;
        const float off = (float)(it % 7) * normal();
        for (int i = 0; i < n; i++) { xf[i] = off + normal() * (float)(1 + it % 20); wf[i] = normal(); bf[i] = normal(); }
        struct ggml_tensor *y = compute(c, ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w), b));
        float *mine = malloc((size_t)n * sizeof(float));
        nn_layer_norm(xf, n, eps, wf, bf, mine);
        for (int i = 0; i < n; i++) { if (f2u(mine[i]) != f2u(((float *)y->data)[i])) dl++; nl++; }
        free(mine);
        ggml_free(c);
    }
    report("layer norm (values)", nl, dl);

    /* every half in (−10, 10), then random floats of several scales (and the edges ±10, ±inf, NaN) */
    const int nh = 65536, nr = 400000;
    struct ggml_context *c = op_ctx((size_t)(nh + nr) * 4 * 3 + 1024 * 1024);
    struct ggml_tensor *x = ggml_new_tensor_1d(c, GGML_TYPE_F32, nh + nr);
    float *xf = (float *)x->data;
    for (int i = 0; i < nh; i++) xf[i] = nn_f16_to_f32((uint16_t)i);
    for (int i = 0; i < nr; i++) xf[nh + i] = normal() * (float)(1 << (i % 5));
    xf[nh] = 10.0f; xf[nh + 1] = -10.0f; xf[nh + 2] = INFINITY; xf[nh + 3] = -INFINITY;
    xf[nh + 4] = nextafterf(10.0f, 0.0f); xf[nh + 5] = nextafterf(-10.0f, 0.0f);
    struct ggml_tensor *y = compute(c, ggml_gelu(c, x));
    float *mine = malloc((size_t)(nh + nr) * sizeof(float));
    nn_gelu(xf, nh + nr, mine);
    long long ng = 0, dg = 0;
    for (int i = 0; i < nh + nr; i++) {
        const float a = mine[i], g = ((float *)y->data)[i];
        if (a != a && g != g) { ng++; continue; }   /* (a NaN in: both NaN, ggml's keeps a payload) */
        if (f2u(a) != f2u(g)) {
            if (dg < 5) fprintf(stderr, "  gelu(%a): mine %a, ggml %a\n", xf[i], a, g);
            dg++;
        }
        ng++;
    }
    free(mine);
    ggml_free(c);
    report("gelu (values)", ng, dg);
}

/* nn_rope_cache + nn_rope against ggml's own rope: NORM and NEOX through ggml_rope_ext, and IMROPE through
 * ggml_rope_multi as Qwen3.5's text gets it (the same position in the first three of its four parts, sections that
 * between them cover every pair); the whole head and a part of it, 1–3 threads */
static void check_rope(void) {
    static const int DIMS[][2] = { { 256, 64 }, { 64, 64 }, { 64, 16 }, { 32, 8 }, { 48, 20 }, { 16, 4 }, { 256, 256 },
                                   { 36, 36 }, { 30, 30 }, { 40, 14 }, { 4, 2 } };
    static const char *NAMES[] = { "rope NORM (values)", "rope NEOX (values)", "rope IMROPE (values)" };
    for (int kind = 0; kind < 3; kind++) {
        long long nv = 0, dv = 0;
        for (size_t z = 0; z < sizeof DIMS / sizeof DIMS[0]; z++)
            for (int it = 0; it < 12; it++) {
                const int hd = DIMS[z][0], nd = DIMS[z][1], heads = 1 + it % 5, rows = it % 3 ? 1 + (int)(rnd() % 90) : 1;
                const int base = (int)(rnd() % 30000), all = rows * heads * hd, parts = kind == 2 ? 4 : 1;
                const float freq = it % 2 ? 1e7f : 1e4f;
                struct ggml_context *c = op_ctx((size_t)all * 4 * 3 + 1024 * 1024);
                struct ggml_tensor *x = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, heads, rows);
                struct ggml_tensor *p = ggml_new_tensor_1d(c, GGML_TYPE_I32, rows * parts);
                for (int i = 0; i < rows * parts; i++) ((int32_t *)p->data)[i] = i < 3 * rows ? base + i % rows : 0;
                float *mine = malloc((size_t)all * 4), *cache = malloc((size_t)rows * nd * 4);
                for (int i = 0; i < all; i++) ((float *)x->data)[i] = normal();
                memcpy(mine, x->data, (size_t)all * 4);
                /* (pair i belongs to section i % 3 while that has room: these sizes leave no pair outside) */
                int sec[4] = { (nd / 2 + 2) / 3, (nd / 2 + 1) / 3, nd / 2 / 3, 0 };
                struct ggml_tensor *y = compute(c, kind == 2
                    ? ggml_rope_multi(c, x, p, NULL, nd, sec, GGML_ROPE_TYPE_IMROPE, 4096, freq, 1, 0, 1, 32, 1)
                    : ggml_rope_ext(c, x, p, NULL, nd, kind ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL, 4096, freq,
                                    1, 0, 1, 32, 1));
                nn_threads(1 + it % 3);
                nn_rope_cache(base, rows, freq, nd, cache);
                nn_rope(mine, rows, heads, hd, nd, kind != 0, cache);
                for (int i = 0; i < all; i++) { dv += f2u(mine[i]) != f2u(((float *)y->data)[i]); nv++; }
                free(mine); free(cache);
                ggml_free(c);
            }
        nn_threads(1);
        report(NAMES[kind], nv, dv);
    }
}

/* nn_silu and nn_gate against ggml_silu and ggml_mul(x, ggml_sigmoid(g)) */
static void check_gates(void) {
    long long ns = 0, ds = 0, dg = 0;
    for (int it = 0; it < 300; it++) {
        const int n = it < 70 ? 1 + it : 1 + (int)(rnd() % 3000), rows = 1 + it % 4, all = n * rows;
        struct ggml_context *c = op_ctx((size_t)all * 4 * 6 + 1024 * 1024);
        struct ggml_tensor *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, rows), *g = ggml_dup_tensor(c, x);
        float *xf = (float *)x->data, *gf = (float *)g->data, *mine = malloc((size_t)all * 4);
        for (int i = 0; i < all; i++) { xf[i] = normal() * (float)(1 + it % 40); gf[i] = normal() * (float)(1 + it % 40); }
        if (it % 10 == 0) { xf[0] = INFINITY; gf[all - 1] = -INFINITY; xf[all / 2] = -200.0f; gf[all / 2] = 200.0f; }
        nn_threads(1 + it % 3);
        nn_silu(xf, rows, n, mine);
        const float *y = (const float *)compute(c, ggml_silu(c, x))->data;
        for (int i = 0; i < all; i++) { ds += !same_f32(mine[i], y[i]); ns++; }
        y = (const float *)compute(c, ggml_mul(c, x, ggml_sigmoid(c, g)))->data;
        memcpy(mine, xf, (size_t)all * 4);
        nn_gate(mine, gf, all);
        for (int i = 0; i < all; i++) dg += !same_f32(mine[i], y[i]);
        free(mine);
        ggml_free(c);
    }
    nn_threads(1);
    report("silu (values)", ns, ds);
    report("sigmoid gate (values)", ns, dg);
}

/* nn_conv against ggml_ssm_conv, 1–9 taps (the models have 4) */
static void check_conv(void) {
    long long nv = 0, dv = 0;
    for (int it = 0; it < 300; it++) {
        const int taps = it % 3 ? 1 + it % 9 : 4, width = 1 + (int)(rnd() % 700), rows = 1 + (int)(rnd() % 50);
        const int in = taps - 1 + rows;
        struct ggml_context *c = op_ctx((size_t)4 * width * (in + taps + rows) + 1024 * 1024);
        struct ggml_tensor *s = ggml_new_tensor_3d(c, GGML_TYPE_F32, in, width, 1);
        struct ggml_tensor *w = ggml_new_tensor_2d(c, GGML_TYPE_F32, taps, width);
        float *sm = malloc((size_t)4 * in * width), *wm = malloc((size_t)4 * taps * width);
        float *mine = malloc((size_t)4 * rows * width);
        for (int ch = 0; ch < width; ch++) {   /* (ggml's has a channel's values side by side, ours a row's) */
            for (int r = 0; r < in; r++) sm[r * width + ch] = ((float *)s->data)[ch * in + r] = normal();
            for (int j = 0; j < taps; j++) wm[j * width + ch] = ((float *)w->data)[ch * taps + j] = normal();
        }
        const float *y = (const float *)compute(c, ggml_ssm_conv(c, s, w))->data;
        nn_threads(1 + it % 3);
        nn_conv(sm, rows, width, wm, taps, mine);
        for (int i = 0; i < rows * width; i++) { dv += f2u(mine[i]) != f2u(y[i]); nv++; }
        free(sm); free(wm); free(mine);
        ggml_free(c);
    }
    nn_threads(1);
    report("short convolution (values)", nv, dv);
}

/* nn_delta_gates + nn_delta against the delta layer's own graph (models/qwen35.cpp from alpha, beta and the convolved
 * q, k, v on): softplus(alpha + dt) · a, sigmoid(beta), build_gdn_l2_norm of q and k, ggml_gated_delta_net with its
 * state. Our rows go in two calls, the second on the state the first left: a prompt cut anywhere is the prompt. The
 * state is compared by value (its zeros' signs are not ggml's: splat16; no output depends on them). Head sizes 128
 * (the models') and others, with and without a rest past the last 64. */
static void check_delta(void) {
    static const int SIZES[] = { 128, 64, 32, 16, 48, 100, 7, 70, 192 };
    long long no = 0, dout = 0, ns = 0, ds = 0;
    for (int it = 0; it < 90; it++) {
        const int n = SIZES[it % 9], kh = 1 + it % 4, heads = kh * (1 + it / 9 % 3), rows = it % 5 ? 1 + (int)(rnd() % 40) : 1;
        const int width = (2 * kh + heads) * n, state = heads * n * n;
        const float eps = it % 2 ? 1e-6f : 1e-5f;
        struct ggml_context *c = op_ctx((size_t)4 * (4 * (size_t)rows * width + 4 * (size_t)state) + 4 * 1024 * 1024);
        struct ggml_tensor *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
        struct ggml_tensor *al = ggml_new_tensor_2d(c, GGML_TYPE_F32, heads, rows), *be = ggml_dup_tensor(c, al);
        struct ggml_tensor *dt = ggml_new_tensor_1d(c, GGML_TYPE_F32, heads), *a = ggml_dup_tensor(c, dt);
        struct ggml_tensor *s0 = ggml_new_tensor_4d(c, GGML_TYPE_F32, n, n, heads, 1);
        for (int i = 0; i < rows * width; i++) ((float *)x->data)[i] = normal();
        /* (an alpha of 100 now and then: 1 + e^100 is past a float, so softplus must take its branch for large values) */
        for (int i = 0; i < rows * heads; i++) {
            ((float *)al->data)[i] = i % 7 == 3 ? 100.0f : normal() * 12;
            ((float *)be->data)[i] = normal() * 3;
        }
        for (int i = 0; i < heads; i++) { ((float *)dt->data)[i] = normal(); ((float *)a->data)[i] = -fabsf(normal()) / 8; }
        for (int i = 0; i < state; i++) ((float *)s0->data)[i] = it % 3 ? normal() : 0.0f;
        float *xm = malloc((size_t)4 * rows * width), *g = malloc((size_t)4 * rows * heads), *b = malloc((size_t)4 * rows * heads);
        float *S = malloc((size_t)4 * state), *out = malloc((size_t)4 * rows * heads * n);
        memcpy(xm, x->data, (size_t)4 * rows * width); memcpy(S, s0->data, (size_t)4 * state);
        memcpy(g, al->data, (size_t)4 * rows * heads); memcpy(b, be->data, (size_t)4 * rows * heads);

        const size_t f = 4, hb = f * n, rb = f * width;
        struct ggml_tensor *q = ggml_view_4d(c, x, n, kh, rows, 1, hb, rb, rb * rows, 0);
        struct ggml_tensor *k = ggml_view_4d(c, x, n, kh, rows, 1, hb, rb, rb * rows, hb * kh);
        struct ggml_tensor *v = ggml_view_4d(c, x, n, heads, rows, 1, hb, rb, rb * rows, hb * 2 * kh);
        q = ggml_scale(c, ggml_rms_norm(c, q, eps / (float)n), 1.0f / sqrtf((float)n));
        k = ggml_scale(c, ggml_rms_norm(c, k, eps / (float)n), 1.0f / sqrtf((float)n));
        struct ggml_tensor *gt = ggml_reshape_4d(c, ggml_mul(c, ggml_softplus(c, ggml_add(c, al, dt)), a), 1, heads, rows, 1);
        struct ggml_tensor *bt = ggml_sigmoid(c, ggml_reshape_4d(c, be, 1, heads, rows, 1));
        const float *y = (const float *)compute(c, ggml_gated_delta_net(c, q, k, v, gt, bt, s0, 1))->data;

        nn_threads(1 + it % 3);
        nn_delta_gates(g, b, rows, heads, (const float *)dt->data, (const float *)a->data);
        const int cut = (int)(rnd() % (uint64_t)rows);
        for (int part = 0; part < 2; part++) {
            const int r0 = part ? cut : 0, r1 = part ? rows : cut;
            const struct nn_delta args = { S, xm + (size_t)r0 * width, g + (size_t)r0 * heads, b + (size_t)r0 * heads,
                                           out + (size_t)r0 * heads * n, r1 - r0, heads, kh, n, eps };
            if (r1 > r0) nn_delta(&args);
        }
        for (int i = 0; i < rows * heads * n; i++) { dout += f2u(out[i]) != f2u(y[i]); no++; }
        for (int i = 0; i < state; i++) { ds += !(S[i] == y[rows * heads * n + i]); ns++; }
        free(xm); free(g); free(b); free(S); free(out);
        ggml_free(c);
    }
    nn_threads(1);
    report("delta net: out (values)", no, dout);
    report("delta net: state (values)", ns, ds);
}

int main(int argc, char **argv) {
    int plant = argc > 1 && strcmp(argv[1], "--plant") == 0;
    int fast = argc > 1 && strcmp(argv[1], "--fast") == 0;
    ggml_cpu_init();
    if (plant) { check_dots(1); printf("planted read not caught\n"); return 3; }
    if (!fast) check_halves();
    check_quant();
    check_dequant();
    check_dots(0);
    for (size_t i = 0; i < sizeof KX8 / sizeof KX8[0]; i++) check_kx8(&KX8[i]);
    check_ops();
    check_fwht();
    check_attention();
    check_bert_ops();
    check_rope();
    check_gates();
    check_conv();
    check_delta();
    check_batch();
    printf(failed ? "kern_check: DIFFERENCES\n" : "kern_check: all equal\n");
    return failed;
}
