/* eval/nn/kern_check.c — nnkern.c against ggml's own code on the same bytes (plan Phases 6.6, 6.7, D17). Dev only:
 * it links a built llama.cpp (the libggml-base and libggml-cpu that llama.cpp and the GGUF runtime run), which CI
 * does not have; eval/tests/test_nn_kernels.lua checks nnkern.c against its Lua twin without it. The bit-for-bit
 * checks of the dots and the ops hold against ggml's x86-64 build for an AVX-512 CPU (llama.cpp's default build
 * there, -march=native), the arithmetic nnkern.c reproduces; another build of ggml sums in other lanes.
 *
 *   eval/nn/kern_check.sh [--asan] [--plant]     builds this with nnkern.c and runs it
 *
 * Checks, each reported as "name: N checked, M differ":
 *   f16 / bf16   every one of the 2^32 floats: nn_f32_to_f16 / nn_f32_to_bf16 against ggml's from_float, bit for bit
 *                (a NaN: both NaN); every one of the 2^16 halves: nn_f16_to_f32 against ggml's to_float.
 *   q8_0 / q8_k  random rows of many shapes (normal, uniform, tiny, huge, zero, ties at .5): the input conversion
 *                against ggml's from_float, byte for byte.
 *   dequant      random blocks of every weight type: against ggml's to_float, bit for bit.
 *   dot          random weights and inputs: nn_linear_* against ggml's vec_dot for the type (the x86 code llama.cpp
 *                runs), bit for bit (both not finite counts as agreeing, and is reported). q4_kx8: 1–37 input rows
 *                against ggml's repacked mul_mat on the same rows repacked as ggml repacks them (its gemm four rows
 *                at a time from ggml_quantize_mat_q8_K_4x8, its gemv for the rest).
 *   dots         nn_dots_f32 / _f16 (n of npad values) against ggml's vec_dot on the row padded with zeros.
 *   softmax      nn_softmax against ggml's ggml_vec_soft_max_f32 driven as ggml_compute_forward_soft_max_f32 does
 *                (scale, the row padded to npad with -inf, the max, 1/sum); swiglu against ggml_vec_swiglu_f32.
 *   layer norm   nn_layer_norm against a ggml graph of ggml_norm, ggml_mul (weight), ggml_add (bias) on random rows.
 *   gelu         nn_gelu against a ggml graph of ggml_gelu: every half in (−10, 10) as a float, and random floats
 *                (the table's rounding of the input included).
 *   batch        a ggml graph's MUL_MAT of 2–31 input rows: nn_linear_f32x16 / f16x16 / bf16x16 (llamafile's
 *                tinyBLAS; d_out not a multiple of 4: the plain rows), Q8_0 / Q5_0 (tinyBLAS_Q0: the plain rows),
 *                Q4_K / Q6_K (8 rows or more: ggml's tiled matmul, nn_linear_q4_kt / q6_kt; fewer: the plain rows).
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
void ggml_quantize_mat_q8_K_4x8(const float *x, void *vy, int64_t k);
double ggml_vec_soft_max_f32(const int n, float *y, const float *x, float max);
void ggml_vec_swiglu_f32(const int n, float *y, const float *x, const float *g);
void ggml_vec_dot_f32(int n, float *s, size_t bs, const float *x, size_t bx, const float *y, size_t by, int nrc);
void ggml_vec_dot_f16(int n, float *s, size_t bs, const uint16_t *x, size_t bx, const uint16_t *y, size_t by, int nrc);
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
    float *x = malloc(CH * sizeof(float));
    uint16_t *a = malloc(CH * 2), *b = malloc(CH * 2);
    long long d16 = 0, dbf = 0, n = 0;
    for (uint64_t base = 0; base < (1ull << 32); base += CH) {
        for (int i = 0; i < CH; i++) x[i] = u2f((uint32_t)(base + i));
        f16c->from_float(x, b, CH);
        for (int i = 0; i < CH; i++) {
            a[i] = nn_f32_to_f16(x[i]);
            if (a[i] != b[i] && !(nan16(a[i]) && nan16(b[i]))) d16++;
        }
        bf->from_float(x, b, CH);
        for (int i = 0; i < CH; i++) {
            a[i] = nn_f32_to_bf16(x[i]);
            if (a[i] != b[i] && !(nanbf(a[i]) && nanbf(b[i]))) dbf++;
        }
        n += CH;
    }
    report("f16: fp32 -> fp16 (all 2^32)", n, d16);
    report("bf16: fp32 -> bf16 (all 2^32)", n, dbf);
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
    free(x); free(a); free(b);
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
    case GGML_TYPE_Q8_0: case GGML_TYPE_Q5_0: s = rnd_scale(); memcpy(p, &s, 2); break;
    case GGML_TYPE_Q4_K: s = rnd_scale(); memcpy(p, &s, 2); s = rnd_scale(); memcpy(p + 2, &s, 2); break;
    case GGML_TYPE_Q6_K: s = rnd_scale(); memcpy(p + 208, &s, 2); break;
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
    { GGML_TYPE_Q4_K, "q4_k", nn_linear_q4_k, nn_dequant_q4_k },
    { GGML_TYPE_Q6_K, "q6_k", nn_linear_q6_k, nn_dequant_q6_k },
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

/* nn_linear_q4_kx8 on `rows` input rows (converted by nn_quant_q8_k) against what ggml's repacked mul_mat
 * (repack.cpp, forward_mul_mat / _one_chunk) runs on them: the first rows − rows % 4 converted four at a time by
 * ggml_quantize_mat_q8_K_4x8 (block_q8_Kx4: d[4], qs[1024], bsums[64] — 1168 bytes, four rows' worth) and computed by
 * ggml_gemm_q4_K_8x8_q8_K, the rest converted by from_float and computed by ggml_gemv_q4_K_8x8_q8_K. Rows up to 37
 * reach the gemm's sixteen-row loop and its four-row one; d_out up to 48 its sixteen-column and eight-column ones.
 * Some inputs plant +a and −a as a block's largest (−a first), where the 4x8 conversion picks the other sign than
 * the row one: counted, to show the case was reached. */
static void check_q4_kx8(void) {
    long long checked = 0, differ = 0, nonfinite = 0, gemm = 0, flipped = 0;
    const struct ggml_type_traits_cpu *q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    for (int it = 0; it < 2000; it++) {
        int nb = 1 + (int)(rnd() % 4), n = nb * 256, d_out = 8 * (1 + (int)(rnd() % 6));
        int rows = it % 4 == 0 ? 1 + (int)(rnd() % 3) : 1 + (int)(rnd() % 37), fours = rows - rows % 4;
        uint8_t *W = malloc((size_t)d_out * nb * 144), *R = malloc((size_t)d_out / 8 * nb * 1152);
        uint8_t *X = malloc((size_t)rows * nb * 292), *Y = malloc((size_t)rows * nb * 292);
        float *x = malloc((size_t)rows * n * sizeof(float));
        float *ours = malloc((size_t)rows * d_out * sizeof(float)), *ref = malloc((size_t)rows * d_out * sizeof(float));
        for (int k = 0; k < d_out * nb; k++) rnd_block(GGML_TYPE_Q4_K, W + 144 * k);
        for (int g = 0; g < d_out / 8; g++)
            for (int b = 0; b < nb; b++) {
                const uint8_t *in[8];
                for (int i = 0; i < 8; i++) in[i] = W + ((size_t)(8 * g + i) * nb + b) * 144;
                repack_q4_kx8(in, R + ((size_t)g * nb + b) * 1152);
            }
        const int shape = it % 8 == 4 ? 0 : it % 8, ties = it % 3 == 1 && shape != 4;
        for (int r = 0; r < rows; r++) {
            float *xr = x + (size_t)r * n;
            fill(xr, n, shape);
            if (ties)
                for (int b = 0; b < nb; b++) {
                    float a = 0.0f;
                    for (int i = 0; i < 256; i++) a = fmaxf(a, fabsf(xr[256 * b + i]));
                    int i1 = (int)(rnd() % 128), i2 = 128 + (int)(rnd() % 128);
                    xr[256 * b + i1] = -2.0f * a - 1.0f; xr[256 * b + i2] = 2.0f * a + 1.0f;
                }
        }
        nn_quant_q8_k(x, rows, n, X);
        nn_linear_q4_kx8(X, rows, n, W, d_out, NULL, ours);
        for (int r = 0; r < fours; r += 4)
            ggml_quantize_mat_q8_K_4x8(x + (size_t)r * n, Y + (size_t)r * nb * 292, n);
        for (int r = fours; r < rows; r++) q8k->from_float(x + (size_t)r * n, Y + (size_t)r * nb * 292, n);
        if (fours) ggml_gemm_q4_K_8x8_q8_K(n, ref, (size_t)d_out, R, Y, fours, d_out);
        for (int r = fours; r < rows; r++)
            ggml_gemv_q4_K_8x8_q8_K(n, ref + (size_t)r * d_out, (size_t)d_out, R, Y + (size_t)r * nb * 292, 1, d_out);
        for (int r = 0; r < fours; r++)
            for (int b = 0; b < nb; b++) {
                float dm, dr;
                memcpy(&dm, Y + ((size_t)(r / 4) * nb + b) * 1168 + 4 * (r % 4), 4);
                memcpy(&dr, X + ((size_t)r * nb + b) * 292, 4);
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
    char name[96];
    snprintf(name, sizeof name, "dot q4_kx8 x q8_K (%lld by the gemm, %lld sign-flipped blocks, %lld inf)", gemm, flipped,
             nonfinite);
    report(name, checked, differ);
}

/* nn_dots_*: n values of npad, against ggml's vec_dot over the rows padded with zeros to npad */
static void check_dots_pad(void) {
    long long checked = 0, d32 = 0, d16 = 0;
    for (int it = 0; it < 3000; it++) {
        int n = 1 + (int)(rnd() % 700), npad = n + (int)(rnd() % 300), stride = npad + (int)(rnd() % 5);
        if (it % 4 == 0) npad = (n + 255) / 256 * 256;            /* llama.cpp's n_kv */
        if (stride < npad) stride = npad;
        float *x = calloc(npad, sizeof(float)), *w = calloc((size_t)stride * 2, sizeof(float));
        uint16_t *xh = calloc(npad, 2), *wh = calloc((size_t)stride * 2, 2);
        for (int i = 0; i < n; i++) {
            x[i] = fabsf(normal()) / n; w[i] = normal(); w[stride + i] = normal();
            xh[i] = nn_f32_to_f16(x[i]); wh[i] = nn_f32_to_f16(w[i]); wh[stride + i] = nn_f32_to_f16(w[stride + i]);
        }
        float ours[2], ref;
        nn_dots_f32(x, n, npad, w, stride, 2, ours);
        for (int r = 0; r < 2; r++) {
            ggml_vec_dot_f32(npad, &ref, 0, x, 0, w + (size_t)r * stride, 0, 1);
            if (f2u(ours[r]) != f2u(ref)) d32++;
        }
        nn_dots_f16(xh, n, npad, wh, stride, 2, ours);
        for (int r = 0; r < 2; r++) {
            ggml_vec_dot_f16(npad, &ref, 0, xh, 0, wh + (size_t)r * stride, 0, 1);
            if (f2u(ours[r]) != f2u(ref)) d16++;
        }
        checked += 2;
        free(x); free(w); free(xh); free(wh);
    }
    report("dots f32 (n of npad)", checked, d32);
    report("dots f16 (n of npad)", checked, d16);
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

        int m = 1 + (int)(rnd() % 2000);
        float *g = malloc(m * sizeof(float)), *u = malloc(m * sizeof(float)), *a = malloc(m * sizeof(float)),
              *b = malloc(m * sizeof(float));
        for (int i = 0; i < m; i++) { g[i] = normal() * (float)(1 + it % 30); u[i] = normal(); }
        if (it % 50 == 0) g[rnd() % m] = (rnd() & 1) ? 120.0f : -120.0f;                 /* exp's flush to 0 / inf */
        nn_swiglu(g, u, m, a);
        ggml_vec_swiglu_f32(m, b, g, u);
        for (int i = 0; i < m; i++) { if (f2u(a[i]) != f2u(b[i])) dw++; nw++; }
        free(g); free(u); free(a); free(b);
    }
    /* a NaN gate and an infinite score in the 16-wide parts: a NaN through v_expf (never cast to an int there:
     * --asan's float-cast-overflow sees it if it is), compared NaN to NaN */
    {
        float g[32], u[32], a[32], b[32], s[32], wp[32], dp[32];
        for (int i = 0; i < 32; i++) { g[i] = normal(); u[i] = normal(); s[i] = normal(); }
        g[3] = NAN;
        nn_swiglu(g, u, 32, a);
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

/* a batch (≥ 2 input rows) of F32 / F16 / BF16 with d_out a multiple of 4: ggml's MUL_MAT op (llamafile's tinyBLAS)
 * against nn_quant_* + nn_linear_*x16, any d_in; with d_out not a multiple of 4 (tinyBLAS declines) against the
 * row-by-row nn_linear_* */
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
            struct ggml_tensor *y = ggml_mul_mat(c, w, x);
            struct ggml_cgraph *gf = ggml_new_graph(c);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(c, gf, 1);
            float *mine = malloc((size_t)m * n * sizeof(float));
            uint16_t *xq = malloc((size_t)k * n * 4);
            if (t == 0) (batch ? nn_linear_f32x16 : nn_linear_f32)(xf, n, k, w->data, m, NULL, mine);
            else if (t == 1) {
                nn_quant_f16(xf, n, k, xq);
                (batch ? nn_linear_f16x16 : nn_linear_f16)(xq, n, k, w->data, m, NULL, mine);
            } else {
                nn_quant_bf16(xf, n, k, xq);
                (batch ? nn_linear_bf16x16 : nn_linear_bf16)(xq, n, k, w->data, m, NULL, mine);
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
    /* Q8_0 and Q5_0 batches (tinyBLAS_Q0_AVX, any d_out): the row-by-row dots. Q4_K (not repacked: a plain context)
     * and Q6_K batches: below 8 input rows ggml's vec_dot (the row-by-row dots), from 8 its tiled matmul (q4_kt,
     * q6_kt) */
    const enum ggml_type qt[4] = { GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };
    const char *qn[4] = { "batch q8_0 (values)", "batch q5_0 (values)", "batch q4_k, 8 rows or more: q4_kt (values)",
                          "batch q6_k, 8 rows or more: q6_kt (values)" };
    const char *qs[4] = { NULL, NULL, "batch q4_k, 2-7 rows (values)", "batch q6_k, 2-7 rows (values)" };
    void (*ql[4])(const void *, int, int, const void *, int, const float *, float *) =
        { nn_linear_q8_0, nn_linear_q5_0, nn_linear_q4_k, nn_linear_q6_k };
    void (*qtl[4])(const void *, int, int, const void *, int, const float *, float *) =
        { nn_linear_q8_0, nn_linear_q5_0, nn_linear_q4_kt, nn_linear_q6_kt };
    for (int t = 0; t < 4; t++) {
        long long nv = 0, dv = 0, ns = 0, ds = 0;
        const int kq = t < 2, bl = kq ? 32 : 256;
        const size_t bb = ggml_type_size(qt[t]), xb = kq ? 34 : 292;
        for (int it = 0; it < 120; it++) {
            const int k = bl * (1 + (int)(rnd() % (kq ? 24 : 8))), m = 1 + (int)(rnd() % 40), n = 2 + (int)(rnd() % 30);
            const size_t wrow = (size_t)(k / bl) * bb;
            struct ggml_context *c = op_ctx(wrow * m + (size_t)k * n * 4 + (size_t)m * n * 4 + 4 * 1024 * 1024);
            struct ggml_tensor *w = ggml_new_tensor_2d(c, qt[t], k, m), *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n);
            uint8_t *wb = (uint8_t *)w->data;
            float *xf = (float *)x->data;
            for (int b = 0; b < m * k / bl; b++) rnd_block(qt[t], wb + (size_t)b * bb);
            for (int i = 0; i < k * n; i++) xf[i] = normal();
            struct ggml_tensor *y = ggml_mul_mat(c, w, x);
            struct ggml_cgraph *gf = ggml_new_graph(c);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(c, gf, 1);
            uint8_t *xq = malloc((size_t)(k / bl) * xb * n);
            float *mine = malloc((size_t)m * n * sizeof(float));
            (kq ? nn_quant_q8_0 : nn_quant_q8_k)(xf, n, k, xq);
            const int tiled = !kq && n >= 8;
            (tiled || kq ? qtl[t] : ql[t])(xq, n, k, wb, m, NULL, mine);
            for (int i = 0; i < m * n; i++) {
                const int d = f2u(mine[i]) != f2u(((float *)y->data)[i]);
                if (kq || tiled) { dv += d; nv++; } else { ds += d; ns++; }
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
        struct ggml_tensor *y = ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w), b);
        struct ggml_cgraph *gf = ggml_new_graph(c);
        ggml_build_forward_expand(gf, y);
        ggml_graph_compute_with_ctx(c, gf, 1);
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
    struct ggml_tensor *y = ggml_gelu(c, x);
    struct ggml_cgraph *gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(c, gf, 1);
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

int main(int argc, char **argv) {
    int plant = argc > 1 && strcmp(argv[1], "--plant") == 0;
    int fast = argc > 1 && strcmp(argv[1], "--fast") == 0;
    ggml_cpu_init();
    if (plant) { check_dots(1); printf("planted read not caught\n"); return 3; }
    if (!fast) check_halves();
    check_quant();
    check_dequant();
    check_dots(0);
    check_q4_kx8();
    check_dots_pad();
    check_ops();
    check_bert_ops();
    check_batch();
    printf(failed ? "kern_check: DIFFERENCES\n" : "kern_check: all equal\n");
    return failed;
}
