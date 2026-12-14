/* nnkern.c — the own engine's arithmetic (plan Phases 6.6, 6.7): one portable C file, no intrinsics, no per-CPU code,
 * no allocation. Lua decides (luamemo/nn/), this computes; every function has a pure-Lua twin in
 * luamemo/nn/kernels_pure.lua with the same arguments, and luamemo/nn/kernels.lua picks one. Bounds are the caller's
 * duty: kernels.lua checks types, counts and block multiples; the buffers' sizes are luamemo/nn/tensor.lua's and the
 * graph's. The only library calls are libm's expf, cosf, sinf, powf and tanhf (llama.cpp calls the same, for the same
 * values; GCC there joins cosf and sinf into sincosf, which glibc answers identically: every float below 2^20
 * compared — build.sh keeps them two calls, as the twin makes them, because macOS's joined __sincosf_stret need not
 * round as cosf and sinf do) and whatever memset / memcpy / memmove / fmaf the compiler emits for a loop or a fused multiply-add the
 * CPU lacks — the tests check that list. The exported functions are declared in nnkern.h.
 *
 * What it computes is what llama.cpp computes on the same file (owner's decision D17, 2026-12-11), bit for bit where
 * llama.cpp runs ggml's x86-64 build for an AVX-512 CPU (GCC -O3 -march=native, its default build there; plan 6.7
 * measured every stage of SmolLM2's graph equal). A matmul first converts its input rows to the weight type's
 * "vec_dot_type", exactly as ggml does on x86, then takes integer dot products with per-block float scales —
 *     weights F32         input F32          nn_linear_f32
 *     weights F16         input F16          nn_quant_f16   + nn_linear_f16
 *     weights BF16        input BF16         nn_quant_bf16  + nn_linear_bf16
 *     weights Q8_0, Q5_0  input Q8_0         nn_quant_q8_0  + nn_linear_q8_0, nn_linear_q5_0
 *     weights Q4_K, Q6_K  input Q8_K         nn_quant_q8_k  + nn_linear_q4_k (nn_linear_q4_kx8), nn_linear_q6_k
 * — and a batch the way llama.cpp computes that many rows: F32 / F16 / BF16 through llamafile's tinyBLAS
 * (nn_linear_*x16), a repacked Q4_K four rows at a time (inside nn_linear_q4_kx8), eight rows or more of Q4_K / Q6_K
 * through ggml's tiled matmul (nn_linear_q4_kt, nn_linear_q6_kt); luamemo/nn/kernels.lua's batch_type picks.
 * The conversions give ggml's bytes exactly (checked against ggml's own from_float, eval/nn/kern_check.c): F16 and
 * BF16 round to nearest even; Q8_0 is x86's quantize_row_q8_0 (scale amax/127 stored as fp16, multiplier 127/amax,
 * round to nearest even); Q8_K is quantize_row_q8_K_ref (multiplier -127/max of the signed largest, nearest int,
 * at most 127, float scale 1/multiplier, sums of 16). The dots' integers are ggml's and so is the order of their
 * float additions: the lanes of its SIMD code, written out below ("the float order of ggml's x86 build"). The
 * dequantisations give ggml's floats bit for bit. On another CPU (ARM, AVX2 only) llama.cpp sums in other lanes and
 * differs from this by rounding; this file gives the same answer on every machine.
 * Every float written is a number or the NaN 0x7fc00000 (canon: LuaJIT misreads other NaNs). nn_f16_to_f32 and the
 * other scalar conversions are exported for eval/nn/kern_check.c, not for Lua: they keep a NaN's payload.
 * An input block that holds an infinity or a NaN gives a NaN scale (and zeros), never a C float-to-int conversion of
 * it (undefined behaviour); its dots are NaN. A finite block past 65504 * 127 overflows the fp16 scale to infinity,
 * byte for byte as ggml does, and its dots are not finite either (llama.cpp's too).
 *
 * Layouts (ggml's, little-endian, as in the file):
 *     Q8_0  34 bytes / 32:  fp16 d; int8 q[32]                                 x = d * q
 *     Q5_0  22 bytes / 32:  fp16 d; uint8 qh[4]; uint8 qs[16]                  x = d * (q5 - 16)
 *     Q4_K 144 bytes / 256: fp16 d, dmin; uint8 scales[12]; uint8 qs[128]      x = d*sc*q4 - dmin*m (8 groups of 32)
 *     Q6_K 210 bytes / 256: uint8 ql[128], qh[64]; int8 scales[16]; fp16 d     x = d*sc*(q6 - 32) (16 groups of 16)
 *     Q8_K 292 bytes / 256: float d; int8 q[256]; int16 bsums[16]              (input only)
 *
 * Build: nnkern/build.sh. It MUST be compiled with -ffp-contract=off: the fused multiply-adds ggml's code has are
 * written out (FMA), and any other one the compiler made would round once where ggml rounds twice.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#include "nnkern.h"   /* the exported functions and NN_ABI: every definition below is checked against it */

#define QK8_0 32
#define QK_K 256
#define Q8_0_BYTES 34
#define Q5_0_BYTES 22
#define Q4_K_BYTES 144
#define Q6_K_BYTES 210
#define Q8_K_BYTES 292

/* The library's ABI version: luamemo refuses a library whose number differs (a stale build is named, not crashed on). */
int nn_abi(void) { return NN_ABI; }

/* ── bits ─────────────────────────────────────────────────────────────────────────────────────────────────────── */
static inline uint32_t f2u(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
static inline uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static inline void wr16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline int is_finite(float f) { return (f2u(f) & 0x7f800000u) != 0x7f800000u; }

/* Every float this library writes is a number or the NaN 0x7fc00000. LuaJIT reads a NaN with other payload bits (one
 * a hostile file can hold, and arithmetic carries along) as a value of a wrong type — nil, a string, a table — so
 * none may reach Lua. */
static inline float canon(float v) { return v != v ? u2f(0x7fc00000u) : v; }

/* fp32 → fp16, round to nearest even (what F16C's vcvtps2ph gives); a NaN becomes the quiet NaN 0x7e00 with its sign. */
uint16_t nn_f32_to_f16(float f) {
    uint32_t x = f2u(f);
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    x &= 0x7fffffffu;
    if (x > 0x7f800000u) return sign | 0x7e00u;
    if (x >= 0x477ff000u) return sign | 0x7c00u;            /* ≥ 65520: rounds to infinity */
    if (x < 0x38800000u) {                                  /* below 2^-14: a subnormal half, or zero */
        if (x <= 0x33000000u) return sign;                  /* ≤ 2^-25: zero (2^-25 itself ties to the even 0) */
        uint32_t m = (x & 0x7fffffu) | 0x800000u;
        int shift = 126 - (int)(x >> 23);                   /* 14 … 24 */
        uint32_t r = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return sign | (uint16_t)r;
    }
    uint32_t r = (x - 0x38000000u) >> 13, rem = x & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) r++;
    return sign | (uint16_t)r;
}

/* fp16 → fp32, exact (a NaN keeps its payload). */
float nn_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) {
        if (m == 0) return u2f(sign);
        e = 1;
        while (!(m & 0x400u)) { m <<= 1; e--; }
        m &= 0x3ffu;
        return u2f(sign | ((e + 112u) << 23) | (m << 13));
    }
    if (e == 31) return u2f(sign | 0x7f800000u | (m << 13));
    return u2f(sign | ((e + 112u) << 23) | (m << 13));
}

/* fp32 → bf16, round to nearest even; a NaN is made quiet (ggml's GGML_FP32_TO_BF16). */
uint16_t nn_f32_to_bf16(float f) {
    uint32_t x = f2u(f);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16) | 64u);
    return (uint16_t)((x + (0x7fffu + ((x >> 16) & 1u))) >> 16);
}

static inline float bf16_to_f32(uint16_t h) { return u2f((uint32_t)h << 16); }

/* Round to the nearest integer, ties to even, for |v| < 2^22 (ggml's nearest_int; _mm256_round_ps(NEAREST) agrees). */
static inline int nearest_int(float v) {
    float t = v + 12582912.f;
    return (int)(f2u(t) & 0x007fffffu) - 0x00400000;
}

/* ── input conversions: rows of n floats (the row's stride is n) → rows in the vec_dot type ─────────────────────── */
void nn_quant_f16(const float *x, int rows, int n, uint16_t *out) {
    for (size_t i = 0, t = (size_t)rows * n; i < t; i++) out[i] = nn_f32_to_f16(x[i]);
}

void nn_quant_bf16(const float *x, int rows, int n, uint16_t *out) {
    for (size_t i = 0, t = (size_t)rows * n; i < t; i++) out[i] = nn_f32_to_bf16(x[i]);
}

/* n a multiple of 32; out holds rows * n/32 blocks of 34 bytes. */
void nn_quant_q8_0(const float *x, int rows, int n, uint8_t *out) {
    size_t nb = (size_t)rows * (n / QK8_0);
    for (size_t b = 0; b < nb; b++, x += QK8_0, out += Q8_0_BYTES) {
        float amax = 0.0f;
        int ok = 1;
        for (int j = 0; j < QK8_0; j++) {
            float a = __builtin_fabsf(x[j]);
            ok &= is_finite(a);
            if (a > amax) amax = a;
        }
        int8_t *q = (int8_t *)(out + 2);
        if (!ok) {
            wr16(out, 0x7e00u);
            for (int j = 0; j < QK8_0; j++) q[j] = 0;
            continue;
        }
        const float d = amax / 127.f;
        wr16(out, nn_f32_to_f16(d));
        const float id = amax != 0.0f ? 127.f / amax : 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            float v = x[j] * id;
            q[j] = (int8_t)nearest_int(v);
        }
    }
}

/* n a multiple of 256; out holds rows * n/256 blocks of 292 bytes. */
void nn_quant_q8_k(const float *x, int rows, int n, uint8_t *out) {
    size_t nb = (size_t)rows * (n / QK_K);
    for (size_t b = 0; b < nb; b++, x += QK_K, out += Q8_K_BYTES) {
        float max = 0.0f, amax = 0.0f;
        int ok = 1;
        for (int j = 0; j < QK_K; j++) {
            float a = __builtin_fabsf(x[j]);
            ok &= is_finite(a);
            if (a > amax) { amax = a; max = x[j]; }
        }
        int8_t *q = (int8_t *)(out + 4);
        uint8_t *bs = out + 4 + QK_K;
        float d;
        if (!ok || amax == 0.0f) {
            d = ok ? 0.0f : u2f(0x7fc00000u);
            for (int j = 0; j < QK_K; j++) q[j] = 0;
            for (int j = 0; j < QK_K / 16; j++) wr16(bs + 2 * j, 0);
        } else {
            const float iscale = -127.f / max;
            for (int j = 0; j < QK_K; j++) {
                int v = nearest_int(iscale * x[j]);
                q[j] = (int8_t)(v < 127 ? v : 127);
            }
            for (int j = 0; j < QK_K / 16; j++) {
                int s = 0;
                for (int i = 0; i < 16; i++) s += q[16 * j + i];
                wr16(bs + 2 * j, (uint16_t)(int16_t)s);
            }
            d = 1.0f / iscale;
        }
        __builtin_memcpy(out, &d, 4);
    }
}

/* ── linear: out[r][j] = dot(input row r, weight row j) (+ bias[j]); the input in the weight type's vec_dot type ─ */
#define ROW_LOOP(XBYTES, WBYTES, DOT) ROWS_LOOP(0, rows, XBYTES, WBYTES, DOT)
#define ROWS_LOOP(R0, R1, XBYTES, WBYTES, DOT)                                                                      \
    for (int r = (R0); r < (R1); r++) {                                                                             \
        const uint8_t *xr = (const uint8_t *)xq + (size_t)r * (XBYTES);                                             \
        float *y = out + (size_t)r * d_out;                                                                         \
        for (int j = 0; j < d_out; j++) {                                                                           \
            const uint8_t *wr = (const uint8_t *)W + (size_t)j * (WBYTES);                                          \
            float s = DOT(xr, wr, d_in);                                                                            \
            y[j] = canon(bias ? s + bias[j] : s);                                                                   \
        }                                                                                                           \
    }

/* ── the float order of ggml's x86 build ──────────────────────────────────────────────────────────────────────────
 * ggml sums in SIMD lanes; each dot below keeps those lanes as arrays and adds them as ggml's code does, so its float
 * is ggml's bit for bit (eval/nn/kern_check.c checks it against ggml's own vec_dot / gemv). FMA is one rounding, as
 * the vfmadd instructions ggml's code holds; nothing else is fused (-ffp-contract=off). Integer lane sums are exact,
 * so only which values share a lane matters, not the order inside it. */
#define FMA(a, b, c) __builtin_fmaf((a), (b), (c))

/* _mm512_reduce_add_ps as GCC expands it: the halves of 8 added, then of 4, then (0 + 2) + (1 + 3) */
static inline float reduce16(const float *v) {
    float h[8], q[4];
    for (int i = 0; i < 8; i++) h[i] = v[i + 8] + v[i];
    for (int i = 0; i < 4; i++) q[i] = h[i + 4] + h[i];
    return (q[0] + q[2]) + (q[1] + q[3]);
}

/* quants.c's hsum_float_8 */
static inline float hsum8(const float *a) { return ((a[4] + a[0]) + (a[6] + a[2])) + ((a[5] + a[1]) + (a[7] + a[3])); }

static inline float h2f(const uint8_t *p, int i) { return nn_f16_to_f32(rd16(p + 2 * i)); }
static inline float b2f(const uint8_t *p, int i) { return bf16_to_f32(rd16(p + 2 * i)); }

/* 64 lanes of FMA → one float, as GGML_F32x16_REDUCE adds its four vectors: (0 + 2) + (1 + 3), then reduce16 */
static inline float reduce64(const float *s) {
    float t[16];
    for (int l = 0; l < 16; l++) t[l] = (s[l] + s[l + 32]) + (s[l + 16] + s[l + 48]);
    return reduce16(t);
}

/* ggml_vec_dot_f32 (AVX-512): 64 values a step in 4 x 16 FMA lanes, reduced; then the rest in order, in a float —
 * GCC compiled that loop as products rounded and added, except the last (rest mod 4), which it fused. The loop runs
 * over npad ≥ n values: those past n are zeros (attention's masked positions), which change no sum but decide where
 * the steps of 64 end and the rest begins. */
static float dot_f32_pad(const float *x, const float *w, int n, int npad) {
    const int np = npad & ~63;
    float acc = 0.0f;
    if (np > 0) {
        float s[64];
        for (int j = 0; j < 64; j++) s[j] = 0.0f;
        const int lim = np < n ? np : n;
        for (int i = 0; i < lim; i += 64) {
            const int m = lim - i < 64 ? lim - i : 64;
            for (int j = 0; j < m; j++) s[j] = FMA(x[i + j], w[i + j], s[j]);
        }
        acc = reduce64(s);
    }
    const int fused = npad - ((npad - np) & 3);
    for (int i = np; i < n && i < fused; i++) acc = acc + x[i] * w[i];
    for (int i = fused; i < n; i++) acc = FMA(x[i], w[i], acc);
    return acc;
}

/* ggml_vec_dot_f16 (AVX-512 without FP16 arithmetic): the halves made floats, 64 a step in 4 x 16 FMA lanes, reduced
 * into a double; the rest, each product a float, added in the double; npad as for dot_f32_pad */
static float dot_f16_pad(const uint8_t *x, const uint8_t *w, int n, int npad) {
    const int np = npad & ~63;
    double acc = 0.0;
    if (np > 0) {
        float s[64];
        for (int j = 0; j < 64; j++) s[j] = 0.0f;
        const int lim = np < n ? np : n;
        for (int i = 0; i < lim; i += 64) {
            const int m = lim - i < 64 ? lim - i : 64;
            for (int j = 0; j < m; j++) s[j] = FMA(h2f(x, i + j), h2f(w, i + j), s[j]);
        }
        acc = (double)reduce64(s);
    }
    for (int i = np; i < n; i++) acc += (double)(h2f(x, i) * h2f(w, i));
    return (float)acc;
}

static float dot_f32(const uint8_t *xb, const uint8_t *wb, int n) {
    return dot_f32_pad((const float *)xb, (const float *)wb, n, n);
}

static float dot_f16(const uint8_t *xb, const uint8_t *wb, int n) { return dot_f16_pad(xb, wb, n, n); }

/* ggml_vec_dot_bf16 (AVX512F without BF16 dots): 32 a step in 2 x 16 lanes (GCC fused the code's multiply and add),
 * each reduced and added to a double, the first then the second; the rest as products of floats added in the double */
static float dot_bf16(const uint8_t *x, const uint8_t *w, int n) {
    float c1[16], c2[16];
    for (int l = 0; l < 16; l++) c1[l] = c2[l] = 0.0f;
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int l = 0; l < 16; l++) {
            c1[l] = FMA(b2f(x, i + l), b2f(w, i + l), c1[l]);
            c2[l] = FMA(b2f(x, i + 16 + l), b2f(w, i + 16 + l), c2[l]);
        }
    double acc = 0.0;
    acc += (double)reduce16(c1);
    acc += (double)reduce16(c2);
    for (; i < n; i++) acc += (double)(b2f(x, i) * b2f(w, i));
    return (float)acc;
}

/* weights Q8_0, input Q8_0 (ggml_vec_dot_q8_0_q8_0, AVX2): per block d = dw·dx; 8 float lanes, lane l the integer sum
 * of values 4l … 4l+3, accumulated by FMA; hsum8 */
static float dot_q8_0(const uint8_t *x, const uint8_t *w, int n) {
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = 0; b < n / QK8_0; b++, x += Q8_0_BYTES, w += Q8_0_BYTES) {
        const int8_t *qx = (const int8_t *)(x + 2), *qw = (const int8_t *)(w + 2);
        const float d = nn_f16_to_f32(rd16(w)) * nn_f16_to_f32(rd16(x));
        for (int l = 0; l < 8; l++) {
            const int q = qw[4 * l] * qx[4 * l] + qw[4 * l + 1] * qx[4 * l + 1] + qw[4 * l + 2] * qx[4 * l + 2]
                        + qw[4 * l + 3] * qx[4 * l + 3];
            acc[l] = FMA(d, (float)q, acc[l]);
        }
    }
    return hsum8(acc);
}

/* weights Q5_0, input Q8_0 (ggml_vec_dot_q5_0_q8_0, AVX2): as Q8_0, the weights' value j (j < 16: qs[j]'s low nibble,
 * else qs[j - 16]'s high nibble; its 5th bit qh bit j) minus 16 */
static float dot_q5_0(const uint8_t *x, const uint8_t *w, int n) {
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = 0; b < n / QK8_0; b++, x += Q8_0_BYTES, w += Q5_0_BYTES) {
        const int8_t *qx = (const int8_t *)(x + 2);
        const uint8_t *qs = w + 6;
        const uint32_t qh = (uint32_t)w[2] | ((uint32_t)w[3] << 8) | ((uint32_t)w[4] << 16) | ((uint32_t)w[5] << 24);
        int v[QK8_0];
        for (int j = 0; j < QK8_0 / 2; j++) {
            v[j] = (int)((qs[j] & 0x0f) | (((qh >> j) & 1u) << 4)) - 16;
            v[j + 16] = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
        }
        const float d = nn_f16_to_f32(rd16(w)) * nn_f16_to_f32(rd16(x));
        for (int l = 0; l < 8; l++) {
            const int q = v[4 * l] * qx[4 * l] + v[4 * l + 1] * qx[4 * l + 1] + v[4 * l + 2] * qx[4 * l + 2]
                        + v[4 * l + 3] * qx[4 * l + 3];
            acc[l] = FMA(d, (float)q, acc[l]);
        }
    }
    return hsum8(acc);
}

/* Q4_K's 6-bit scale and min of group j (0..7) from its 12 bytes (ggml's get_scale_min_k4). */
static inline void scale_min_k4(int j, const uint8_t *q, int *sc, int *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static inline float q8k_d(const uint8_t *x) { float d; __builtin_memcpy(&d, x, 4); return d; }
static inline int q8k_bsum(const uint8_t *x, int j) { return (int16_t)rd16(x + 4 + QK_K + 2 * j); }

/* Q4_K's value e (0..255) of a block: each 64 values are 32 bytes, the low nibbles values 64k … 64k+31 (group 2k),
 * the high nibbles the next 32 (group 2k+1) */
static inline int q4k_value(const uint8_t *qs, int e) {
    const uint8_t b = qs[32 * (e / 64) + (e % 32)];
    return (e % 64) < 32 ? (b & 0x0f) : (b >> 4);
}

/* weights Q4_K, input Q8_K (ggml_vec_dot_q4_K_q8_K, AVX2): per block d = dy·d, dmin = −dy·dmin; 8 float lanes, lane l
 * the integer sum over the 8 groups of scale · (values 4l … 4l+3 of the group, times the input's); 4 lanes for the
 * mins, lane m = min(2m)·sum(2m) + min(2m+1)·sum(2m+1) (a group's input sum: two of Q8_K's sums of 16); both by FMA;
 * hsum8 of the first plus (0 + 2) + (1 + 3) of the second */
static float dot_q4_k(const uint8_t *x, const uint8_t *w, int n) {
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, accm[4] = { 0, 0, 0, 0 };
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q4_K_BYTES) {
        const uint8_t *qs = w + 16;
        const int8_t *q8 = (const int8_t *)(x + 4);
        const float dy = q8k_d(x);
        const float d = dy * nn_f16_to_f32(rd16(w)), dmin = -dy * nn_f16_to_f32(rd16(w + 2));
        int sc[8], mn[8];
        for (int g = 0; g < 8; g++) scale_min_k4(g, w + 4, &sc[g], &mn[g]);
        for (int m = 0; m < 4; m++) {
            const int prod = mn[2 * m] * (q8k_bsum(x, 4 * m) + q8k_bsum(x, 4 * m + 1))
                           + mn[2 * m + 1] * (q8k_bsum(x, 4 * m + 2) + q8k_bsum(x, 4 * m + 3));
            accm[m] = FMA(dmin, (float)prod, accm[m]);
        }
        int lane[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int g = 0; g < 8; g++)
            for (int l = 0; l < 8; l++) {
                int s = 0;
                for (int k = 0; k < 4; k++) s += q4k_value(qs, 32 * g + 4 * l + k) * q8[32 * g + 4 * l + k];
                lane[l] += sc[g] * s;
            }
        for (int l = 0; l < 8; l++) acc[l] = FMA(d, (float)lane[l], acc[l]);
    }
    return hsum8(acc) + ((accm[0] + accm[2]) + (accm[1] + accm[3]));
}

/* weights Q4_K repacked 8 rows at a time — what llama.cpp runs for a Q4_K matmul weight whose row count is a multiple
 * of 8: one lane per weight row; the exact integers isum = Σ scale·dot and imin = Σ min·(the group's input sum) over
 * `per` groups of 32, then acc = FMA(isum, d·dy, acc) and accm = FMA(imin, dmin·dy, accm); the row's value acc − accm.
 * ggml_gemv_q4_K_8x8_q8_K (one input row) takes a whole block per FMA (per = 8); ggml_gemm_q4_K_8x8_q8_K (four input
 * rows at a time, AVX-512 and AVX2 alike) one pair of groups (per = 2). The gemm reads its input from
 * ggml_quantize_mat_q8_K_4x8, which differs from quantize_row_q8_K only when +amax and −amax are both in a block: it
 * takes the positive one where the row quantiser takes the first. That negates q, d and the sums exactly (nearest even
 * is symmetric), and every product here has one factor from q or the sums and one from d: the floats are the same. */
static inline float q4_kx8_dot(const uint8_t *x, const uint8_t *w, int n, int per) {
    float acc = 0.0f, accm = 0.0f;
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q4_K_BYTES) {
        const uint8_t *qs = w + 16;
        const int8_t *q8 = (const int8_t *)(x + 4);
        const float dy = q8k_d(x);
        const float dd = nn_f16_to_f32(rd16(w)) * dy, dm = nn_f16_to_f32(rd16(w + 2)) * dy;
        for (int g0 = 0; g0 < 8; g0 += per) {
            int isum = 0, imin = 0;
            for (int g = g0; g < g0 + per; g++) {
                int sc, m, dot = 0;
                scale_min_k4(g, w + 4, &sc, &m);
                for (int e = 32 * g; e < 32 * g + 32; e++) dot += q4k_value(qs, e) * q8[e];
                isum += sc * dot;
                imin += m * (q8k_bsum(x, 2 * g) + q8k_bsum(x, 2 * g + 1));
            }
            acc = FMA((float)isum, dd, acc);
            accm = FMA((float)imin, dm, accm);
        }
    }
    return acc - accm;
}
static float dot_q4_kx8(const uint8_t *x, const uint8_t *w, int n) { return q4_kx8_dot(x, w, n, 8); }
static float dot_q4_kx8_gemm(const uint8_t *x, const uint8_t *w, int n) { return q4_kx8_dot(x, w, n, 2); }

/* Q6_K's value e (0..255) of a block, 0..63 (the −32 is applied through the input's sums): each 128 values take 64 ql
 * bytes and 32 qh bytes; value l + 32k (k = 0..3) of a half is ql[l + 32(k&1)]'s low (k < 2) or high nibble with
 * qh[l]'s bits 2k, 2k+1 above it */
static inline int q6k_value(const uint8_t *w, int e) {
    const int h = e / 128, k = (e % 128) / 32, l = e % 32;
    const uint8_t b = w[64 * h + l + 32 * (k & 1)];
    const int lo = k < 2 ? (b & 0x0f) : (b >> 4);
    return lo | (((w[128 + 32 * h + l] >> (2 * k)) & 3) << 4);
}

/* weights Q6_K, input Q8_K (ggml_vec_dot_q6_K_q8_K, AVX2): per block d = dy·d; 8 float lanes, lane l the integer sum
 * over the 8 runs of 32 of scale · (values 4l … 4l+3 of the run, times the input's) — lanes 0-3 take the run's first
 * scale, 4-7 its second — minus 32·(scale(2l)·sum(2l) + scale(2l+1)·sum(2l+1)) of Q8_K's sums of 16; by FMA; hsum8 */
static float dot_q6_k(const uint8_t *x, const uint8_t *w, int n) {
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q6_K_BYTES) {
        const int8_t *sc = (const int8_t *)(w + 192);
        const int8_t *q8 = (const int8_t *)(x + 4);
        const float d = q8k_d(x) * nn_f16_to_f32(rd16(w + 208));
        int lane[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int r = 0; r < 8; r++)
            for (int l = 0; l < 8; l++) {
                int s = 0;
                for (int k = 0; k < 4; k++) s += q6k_value(w, 32 * r + 4 * l + k) * q8[32 * r + 4 * l + k];
                lane[l] += sc[2 * r + (l >= 4)] * s;
            }
        for (int l = 0; l < 8; l++) {
            lane[l] -= 32 * (sc[2 * l] * q8k_bsum(x, 2 * l) + sc[2 * l + 1] * q8k_bsum(x, 2 * l + 1));
            acc[l] = FMA(d, (float)lane[l], acc[l]);
        }
    }
    return hsum8(acc);
}

/* A batch of eight input rows or more of Q4_K (not repacked) or Q6_K goes through ggml's tiled matmul
 * (ggml-cpu/tiled: ggml_compute_forward_mul_mat_tiled, AVX-512 VNNI microkernel; the input still Q8_K): per block the
 * exact integers s1 = Σ scale·(dot − BIAS·sum) and, for Q4_K, s2 = Σ min·sum over its groups (Q4_K: 8 of 32, BIAS 0;
 * Q6_K: 16 of 16, BIAS 32 — its values are taken 0..63 and the −32 comes from the input's sums), then
 * r = (float)s1·d, for Q4_K r = FMA(−dmin, (float)s2, r) (fnmadd), and acc = FMA(r, dy, acc) (written as a product
 * and a sum, which GCC fuses) ("q4_kt", "q6_kt") */
static float dot_q4_kt(const uint8_t *x, const uint8_t *w, int n) {
    float acc = 0.0f;
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q4_K_BYTES) {
        const uint8_t *qs = w + 16;
        const int8_t *q8 = (const int8_t *)(x + 4);
        int s1 = 0, s2 = 0;
        for (int g = 0; g < 8; g++) {
            int sc, m, dot = 0;
            scale_min_k4(g, w + 4, &sc, &m);
            for (int e = 32 * g; e < 32 * g + 32; e++) dot += q4k_value(qs, e) * q8[e];
            s1 += sc * dot;
            s2 += m * (q8k_bsum(x, 2 * g) + q8k_bsum(x, 2 * g + 1));
        }
        float r = (float)s1 * nn_f16_to_f32(rd16(w));
        r = FMA(-nn_f16_to_f32(rd16(w + 2)), (float)s2, r);
        acc = FMA(r, q8k_d(x), acc);
    }
    return acc;
}
static float dot_q6_kt(const uint8_t *x, const uint8_t *w, int n) {
    float acc = 0.0f;
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q6_K_BYTES) {
        const int8_t *sc = (const int8_t *)(w + 192);
        const int8_t *q8 = (const int8_t *)(x + 4);
        int s1 = 0;
        for (int s = 0; s < 16; s++) {
            int dot = 0;
            for (int e = 16 * s; e < 16 * s + 16; e++) dot += q6k_value(w, e) * q8[e];
            s1 += sc[s] * (dot - 32 * q8k_bsum(x, s));
        }
        const float r = (float)s1 * nn_f16_to_f32(rd16(w + 208));
        acc = FMA(r, q8k_d(x), acc);
    }
    return acc;
}

/* xq: rows input rows in the vec_dot type (rows of d_in values); W: d_out weight rows of d_in; bias: d_out or NULL;
 * out: rows * d_out floats. d_in a multiple of the block (32 for Q8_0 / Q5_0, 256 for Q4_K / Q6_K). */
void nn_linear_f32(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)d_in * 4, (size_t)d_in * 4, dot_f32)
}

/* A batch (two input rows or more) of F32, F16 or BF16 goes through llamafile's tinyBLAS when d_out is a multiple of
 * 4 (ggml_compute_forward_mul_mat → llamafile_sgemm, AVX-512: tinyBLAS<16, __m512, …>): one accumulator of 16 lanes,
 * lane l = fma over values l, l+16, l+32, … in order — the last n mod 16 values one more fma into lanes 0, 1, …
 * (load_partial) — then reduce16. Each output is that dot whatever the tiling, so these are the same rows → outputs
 * as nn_linear_*, in that order ("x16"). (A lane starts at +0 and never becomes −0, so lanes a partial load leaves
 * alone are what its zeros would give.) */
static float dot16_f32(const uint8_t *xb, const uint8_t *wb, int n) {
    const float *x = (const float *)xb, *w = (const float *)wb;
    float c[16] = { 0 };
    for (int i = 0; i < n; i++) c[i % 16] = FMA(w[i], x[i], c[i % 16]);
    return reduce16(c);
}
static float dot16_f16(const uint8_t *x, const uint8_t *w, int n) {
    float c[16] = { 0 };
    for (int i = 0; i < n; i++) c[i % 16] = FMA(h2f(w, i), h2f(x, i), c[i % 16]);
    return reduce16(c);
}
static float dot16_bf16(const uint8_t *x, const uint8_t *w, int n) {
    float c[16] = { 0 };
    for (int i = 0; i < n; i++) c[i % 16] = FMA(b2f(w, i), b2f(x, i), c[i % 16]);
    return reduce16(c);
}
void nn_linear_f32x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)d_in * 4, (size_t)d_in * 4, dot16_f32)
}
void nn_linear_f16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)d_in * 2, (size_t)d_in * 2, dot16_f16)
}
void nn_linear_bf16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)d_in * 2, (size_t)d_in * 2, dot16_bf16)
}
void nn_linear_f16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)d_in * 2, (size_t)d_in * 2, dot_f16)
}
void nn_linear_bf16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)d_in * 2, (size_t)d_in * 2, dot_bf16)
}
void nn_linear_q8_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)(d_in / QK8_0) * Q8_0_BYTES, (size_t)(d_in / QK8_0) * Q8_0_BYTES, dot_q8_0)
}
void nn_linear_q5_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)(d_in / QK8_0) * Q8_0_BYTES, (size_t)(d_in / QK8_0) * Q5_0_BYTES, dot_q5_0)
}
void nn_linear_q4_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q4_K_BYTES, dot_q4_k)
}
/* the same weights as llama.cpp computes them once repacked (d_out a multiple of 8; the rows stay in the file's
 * layout, only the arithmetic is the repacked kernel's). Its mul_mat (repack.cpp, forward_mul_mat_one_chunk) takes
 * every input row of the batch at once: the gemm over the first rows − rows % 4, the gemv over the rest */
void nn_linear_q4_kx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    const size_t xb = (size_t)(d_in / QK_K) * Q8_K_BYTES, wb = (size_t)(d_in / QK_K) * Q4_K_BYTES;
    ROWS_LOOP(0, rows - rows % 4, xb, wb, dot_q4_kx8_gemm)
    ROWS_LOOP(rows - rows % 4, rows, xb, wb, dot_q4_kx8)
}
void nn_linear_q6_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q6_K_BYTES, dot_q6_k)
}
void nn_linear_q4_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q4_K_BYTES, dot_q4_kt)
}
void nn_linear_q6_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out) {
    ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q6_K_BYTES, dot_q6_kt)
}

/* ── dequantisation: n values (a multiple of the block) to floats, in ggml's order of operations (ggml's floats bit
 * for bit, but a NaN is always 0x7fc00000: canon) ───────────────────────────────────────────────────────────────── */
void nn_dequant_f16(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int i = 0; i < n; i++) out[i] = canon(nn_f16_to_f32(rd16(p + 2 * i)));
}
void nn_dequant_bf16(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int i = 0; i < n; i++) out[i] = canon(bf16_to_f32(rd16(p + 2 * i)));
}
void nn_dequant_q8_0(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK8_0; b++, p += Q8_0_BYTES, out += QK8_0) {
        const float d = nn_f16_to_f32(rd16(p));
        const int8_t *q = (const int8_t *)(p + 2);
        for (int j = 0; j < QK8_0; j++) out[j] = canon(q[j] * d);
    }
}
void nn_dequant_q5_0(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK8_0; b++, p += Q5_0_BYTES, out += QK8_0) {
        const float d = nn_f16_to_f32(rd16(p));
        uint32_t qh = (uint32_t)p[2] | ((uint32_t)p[3] << 8) | ((uint32_t)p[4] << 16) | ((uint32_t)p[5] << 24);
        const uint8_t *qs = p + 6;
        for (int j = 0; j < QK8_0 / 2; j++) {
            int x0 = (int)((qs[j] & 0x0f) | (((qh >> j) & 1u) << 4)) - 16;
            int x1 = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            out[j] = canon(x0 * d);
            out[j + QK8_0 / 2] = canon(x1 * d);
        }
    }
}
void nn_dequant_q4_k(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK_K; b++, p += Q4_K_BYTES) {
        const float d = nn_f16_to_f32(rd16(p)), min = nn_f16_to_f32(rd16(p + 2));
        const uint8_t *q = p + 16;
        for (int g = 0; g < 8; g += 2, q += 32) {
            int sc, m;
            scale_min_k4(g, p + 4, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            scale_min_k4(g + 1, p + 4, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++) *out++ = canon(d1 * (q[l] & 0x0f) - m1);
            for (int l = 0; l < 32; l++) *out++ = canon(d2 * (q[l] >> 4) - m2);
        }
    }
}
void nn_dequant_q6_k(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK_K; b++, p += Q6_K_BYTES) {
        const float d = nn_f16_to_f32(rd16(p + 208));
        const uint8_t *ql = p, *qh = p + 128;
        const int8_t *sc = (const int8_t *)(p + 192);
        for (int h = 0; h < 2; h++, out += 128, ql += 64, qh += 32, sc += 8) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l] = canon(d * sc[is] * q1);
                out[l + 32] = canon(d * sc[is + 2] * q2);
                out[l + 64] = canon(d * sc[is + 4] * q3);
                out[l + 96] = canon(d * sc[is + 6] * q4);
            }
        }
    }
}

/* ── the graph's other operations, as ggml-cpu computes them for one token (ops.cpp, vec.h, vec.cpp) ─────────────── */

/* RMS_NORM then MUL by the weight: each x·x a float, summed in a double; mean = (float)(sum / n);
 * scale = 1/sqrtf(mean + eps); out = (x·scale)·w */
void nn_rms_norm(const float *x, int n, float eps, const float *w, float *out) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    const float mean = (float)(sum / n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = 0; i < n; i++) out[i] = canon((x[i] * scale) * w[i]);
}

/* ROPE's cache for one position (ggml_rope_cache_init without scaling): theta_scale = powf(freq_base, −2/n_dims);
 * theta = pos, then ·theta_scale per pair; cache[2i] = cosf(theta), cache[2i+1] = sinf(theta) (libm's, as ggml) —
 * n_dims / 2 pairs */
void nn_rope_cache(int pos, float freq_base, int n_dims, float *cache) {
    const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
    float theta = (float)pos;
    for (int i = 0; i < n_dims / 2; i++) {
        cache[2 * i] = canon(cosf(theta));
        cache[2 * i + 1] = canon(sinf(theta));
        theta = theta * theta_scale;
    }
}

/* ROPE NORM (adjacent pairs) on heads rows of hd values, in place: x0' = x0·cos − x1·sin, x1' = x0·sin + x1·cos as
 * GCC compiled ggml's rotate_pairs — the first product of each fused with the second rounded */
void nn_rope_norm(float *x, int heads, int hd, const float *cache) {
    for (int h = 0; h < heads; h++, x += hd)
        for (int i = 0; i < hd / 2; i++) {
            const float x0 = x[2 * i], x1 = x[2 * i + 1], c = cache[2 * i], s = cache[2 * i + 1];
            x[2 * i] = canon(FMA(x0, c, -(x1 * s)));
            x[2 * i + 1] = canon(FMA(x0, s, x1 * c));
        }
}

/* ggml_v_expf (AVX-512: ARM's routine, ~1.5 ulp; |n| > 192 flushes to 0 or infinity), one lane */
static inline float v_expf(float x) {
    const float r = 0x1.8p23f;
    const float z = FMA(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = FMA(-n, 0x1.7f7d1cp-20f, FMA(-n, 0x1.62e4p-1f, x));
    const float u = b * b;
    const float j = FMA(FMA(FMA(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u, FMA(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u,
                        FMA(0x1.ffffecp-1f, b, 1.0f));
    if (n != n) return n;   /* a NaN input (a NaN weight, or inf − inf in a softmax): NaN, never (int)NaN below */
    if (fabsf(n) > 192.0f) return n <= 0.0f ? 0.0f : INFINITY;
    /* _mm512_scalef_ps(j, n) = j·2^n rounded once: exact in a double (|n| ≤ 192), then rounded to a float */
    union { double d; uint64_t u; } p2;
    p2.u = (uint64_t)((int)n + 1023) << 52;
    return (float)((double)j * p2.d);
}

/* ggml_v_silu: x / (1 + v_expf(0 − x)) */
static inline float v_silu(float x) { return x / (1.0f + v_expf(0.0f - x)); }

/* SWIGLU (ggml_vec_swiglu_f32, AVX-512): out = silu(g)·u, 16 values at a time by v_silu, the rest by
 * x / (1 + expf(−x)) (libm's, as ggml); out may be u */
void nn_swiglu(const float *g, const float *u, int n, float *out) {
    int i = 0;
    for (; i + 15 < n; i += 16)
        for (int l = 0; l < 16; l++) out[i + l] = canon(v_silu(g[i + l]) * u[i + l]);
    for (; i < n; i++) out[i] = canon(g[i] / (1.0f + expf(-g[i])) * u[i]);
}

/* SOFT_MAX_EXT for one row of attention scores, in place (ggml_compute_forward_soft_max_f32): s·scale, the max, then
 * exp(s − max) — 16 at a time by v_expf, each 16 reduced (reduce16) and added to a double, the rest by libm's expf
 * added one by one — and s·(float)(1/sum). The row is npad long in llama.cpp (its n_kv); the values past n are
 * masked (−inf): their exp is 0, so only where the runs of 16 end depends on npad. */
void nn_softmax(float *s, int n, int npad, float scale) {
    float max = -INFINITY;
    for (int i = 0; i < n; i++) {
        s[i] = s[i] * scale;
        if (s[i] > max) max = s[i];
    }
    double sum = 0.0;
    int i = 0;
    for (; i + 15 < npad && i < n; i += 16) {
        float e[16];
        for (int l = 0; l < 16; l++) e[l] = i + l < n ? v_expf(s[i + l] - max) : 0.0f;
        for (int l = 0; l < 16 && i + l < n; l++) s[i + l] = e[l];
        sum += (double)reduce16(e);
    }
    for (; i < n; i++) {
        s[i] = expf(s[i] - max);
        sum += (double)s[i];
    }
    const float inv = (float)(1.0 / sum);
    for (int j = 0; j < n; j++) s[j] = canon(s[j] * inv);
}

/* out[j] = dot(x, row j) for nrows rows of W, row j at W + j·stride values: n values of each, in a loop of npad
 * (attention's V·p over llama.cpp's n_kv, the values past n masked: dot_f32_pad / dot_f16_pad) */
void nn_dots_f32(const void *x, int n, int npad, const void *W, int stride, int nrows, float *out) {
    for (int j = 0; j < nrows; j++)
        out[j] = canon(dot_f32_pad((const float *)x, (const float *)W + (size_t)j * stride, n, npad));
}
void nn_dots_f16(const void *x, int n, int npad, const void *W, int stride, int nrows, float *out) {
    for (int j = 0; j < nrows; j++)
        out[j] = canon(dot_f16_pad((const uint8_t *)x, (const uint8_t *)W + (size_t)j * stride * 2, n, npad));
}

/* NORM then MUL by the weight and ADD the bias (BERT's layer norm; ggml_compute_forward_norm_f32): the sum of x in a
 * double, mean = (float)sum / n; the deviations x − mean, their squares reduced 16 at a time (reduce16) into a double,
 * the rest added one by one; variance = (float)(sum / n); scale = 1/sqrtf(variance + eps); out = ((x − mean)·scale)·w
 * + b (b may be NULL: no bias); out may be x */
void nn_layer_norm(const float *x, int n, float eps, const float *w, const float *b, float *out) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)x[i];
    const float mean = (float)s / (float)n;
    double v = 0.0;
    int i = 0;
    for (; i + 15 < n; i += 16) {
        float sq[16];
        for (int l = 0; l < 16; l++) {
            const float d = x[i + l] - mean;
            out[i + l] = d;
            sq[l] = d * d;
        }
        v += (double)reduce16(sq);
    }
    for (; i < n; i++) {
        const float d = x[i] - mean;
        out[i] = d;
        v += (double)(d * d);
    }
    const float variance = (float)(v / n);
    const float scale = 1.0f / sqrtf(variance + eps);
    for (int j = 0; j < n; j++) {
        const float y = (out[j] * scale) * w[j];
        out[j] = canon(b ? y + b[j] : y);
    }
}

/* GELU (ggml_vec_gelu_f32 with GGML_GELU_FP16): x ≤ −10 → 0, x ≥ 10 → x, else ggml's table: x rounded to fp16, the
 * tanh approximation 0.5·f·(1 + tanhf(√(2/π)·f·(1 + 0.044715·f·f))) of that value (libm's tanhf; GCC fused
 * 1 + (0.044715·f)·f), rounded to fp16 again; out may be x */
static inline float gelu_f32(float f) {
    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f, GELU_COEF_A = 0.044715f;
    return 0.5f * f * (1.0f + tanhf(SQRT_2_OVER_PI * f * FMA(GELU_COEF_A * f, f, 1.0f)));
}
void nn_gelu(const float *x, int n, float *out) {
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        if (v <= -10.0f) out[i] = 0.0f;
        else if (v >= 10.0f) out[i] = v;
        else out[i] = canon(nn_f16_to_f32(nn_f32_to_f16(gelu_f32(nn_f16_to_f32(nn_f32_to_f16(v))))));
    }
}
