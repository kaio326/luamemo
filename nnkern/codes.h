/* nnkern/codes.h — a model whose layers work on whole numbers (plan 8.7b: Gemma 4 E2B "mobile"); a part of nnkern.c,
 * included there.
 *
 * Such a model was trained with every matmul's input and output rounded to 8-bit codes, one fixed scale a layer, and
 * its weights stored as 2-, 4- or 8-bit codes with one scale a weight row. A row's sum of products is then a whole
 * number that fits 32 bits, exact in any order. What follows a sum is a fixed chain of single float operations on that
 * one value (made a float, times a scale, …), each rounded as IEEE says: so every build and every thread count gives the
 * same bits. The model's rule: code = round(value / scale), half to even, clipped to −128 … 127.
 *
 * Weights lie in tiles of 16 rows, a tile in groups of 64 bytes: 4 bytes a row, side by side. A byte holds S = 8 / bits
 * codes ("planes"), the lowest bits first: byte i of row j in group k is at 64·k + 4·j + i and its plane s is the row's
 * code of input 4·(S·k + s) + i, stored as code + 2^(bits − 1) (never negative). So a tile takes d_in · 2 · bits bytes,
 * d_out is a multiple of 16 and d_in one of 4·S. The dot is dp4u's; an 8-bit code goes through it as two halves of 4
 * bits, low + 16 · high. */

/* v → its code (a NaN: 127; code_rows counts them). Clipped before it is rounded: the same code, and nearest_int takes
 * only values below 2^22. */
static inline int32_t code_of(float v) {
    v = v < 127.0f ? v : 127.0f;
    v = v > -128.0f ? v : -128.0f;
    return nearest_int(v);
}
/* n values → codes at q; their sum added to *sum. Returns how many were NaN. */
static inline int code_run(const float *v, int n, int8_t *q, int32_t *sum) {
    int32_t s = 0, bad = 0;
    for (int i = 0; i < n; i++) {
        const int32_t c = code_of(v[i]);
        bad += v[i] != v[i];
        q[i] = (int8_t)c;
        s += c;
    }
    *sum += s;
    return bad;
}

/* What makes a layer's input codes, rows of n, over the pool: x · inv (nn_codes); T[g] · u of two rows of codes, or
 * T[g] · y (the gates: g one of 256 codes, so a table holds the activation and both scales). */
struct code_rows { const float *x, *T; const int8_t *g, *u; float inv; int n; int8_t *q; int32_t *sum; atomic_int *bad; };
static void code_rows(const void *ctx, int r0, int r1) {
    const struct code_rows *a = (const struct code_rows *)ctx;
    int bad = 0;
    for (int r = r0; r < r1; r++) {
        const size_t at = (size_t)r * a->n;
        int32_t sum = 0;
        for (int i = 0; i < a->n; i += 64) {
            const int n = a->n - i < 64 ? a->n - i : 64;
            float f[64];
            if (!a->T) for (int j = 0; j < n; j++) f[j] = a->x[at + i + j] * a->inv;
            else {
                const int8_t *g = a->g + at + i;
                for (int j = 0; j < n; j++) f[j] = a->T[g[j] + 128];
                if (a->u) for (int j = 0; j < n; j++) f[j] *= (float)a->u[at + i + j];
                else for (int j = 0; j < n; j++) f[j] *= a->x[at + i + j];
            }
            bad += code_run(f, n, a->q + at + i, &sum);
        }
        a->sum[r] = sum;
    }
    if (bad) atomic_fetch_add_explicit(a->bad, bad, memory_order_relaxed);
}
static int code_job(struct code_rows a, int rows) {
    atomic_int bad = 0;
    a.bad = &bad;
    rows_par(code_rows, &a, rows, a.n);
    return atomic_load_explicit(&bad, memory_order_relaxed);
}
int nn_codes(const float *x, int rows, int n, float inv, int8_t *q, int32_t *sum) {
    return code_job((struct code_rows){ .x = x, .inv = inv, .n = n, .q = q, .sum = sum }, rows);
}
int nn_codes_gate(const int8_t *g, const int8_t *u, const float *T, int rows, int n, int8_t *q, int32_t *sum) {
    return code_job((struct code_rows){ .g = g, .u = u, .T = T, .n = n, .q = q, .sum = sum }, rows);
}
int nn_codes_gatef(const int8_t *g, const float *y, const float *T, int rows, int n, int8_t *q, int32_t *sum) {
    return code_job((struct code_rows){ .g = g, .x = y, .T = T, .n = n, .q = q, .sum = sum }, rows);
}

/* A row of n floats as 16-bit codes, for the head, whose input has no fixed range: whole numbers v = round(x / step),
 * step = the largest |x| / 32000, as two rows of 8-bit codes, v = 256 · hi + lo (nn_codes_linear's `wide`). Returns the
 * step; NaN when x holds a NaN or an infinity (the codes are then 0); 1, with codes of 0, when every |x| is below what a
 * float's step can be (32000 · 2^−126). */
float nn_codes16(const float *x, int n, int8_t *q, int32_t *sum) {
    uint32_t top = 0;
    for (int i = 0; i < n; i++) {
        const uint32_t b = f2u(x[i]) & 0x7fffffffu;
        top = b > top ? b : top;
    }
    float step = u2f(top) / 32000.0f;
    sum[0] = sum[1] = 0;
    if (top >= 0x7f800000u || step < 0x1p-126f) {
        for (int i = 0; i < 2 * n; i++) q[i] = 0;
        return top >= 0x7f800000u ? u2f(0x7fc00000u) : 1.0f;
    }
    int32_t hi = 0, lo = 0;
    for (int i = 0; i < n; i++) {
        const int32_t v = nearest_int(x[i] / step), h = (v + 128) >> 8, l = v - h * 256;
        q[i] = (int8_t)h;
        q[n + i] = (int8_t)l;
        hi += h;
        lo += l;
    }
    sum[0] = hi;
    sum[1] = lo;
    return step;
}

/* 64 bytes of weights, and one plane of them: each byte's bits shift … shift + B − 1 (M = 2^B − 1) */
#if defined(__AVX512BW__)
typedef __m512i ubytes64;
static inline ubytes64 ld64u(const uint8_t *p) { return _mm512_loadu_si512(p); }
static inline ubytes64 plane64(ubytes64 v, const int shift, const int M) {
    return _mm512_and_si512(shift ? _mm512_srli_epi16(v, (unsigned)shift) : v, _mm512_set1_epi8((char)M));
}
#elif defined(__AVX2__)
typedef struct { __m256i a, b; } ubytes64;
static inline ubytes64 ld64u(const uint8_t *p) {
    return (ubytes64){ _mm256_loadu_si256((const __m256i *)(const void *)p),
                       _mm256_loadu_si256((const __m256i *)(const void *)(p + 32)) };
}
static inline ubytes64 plane64(ubytes64 v, const int shift, const int M) {
    const __m256i m = _mm256_set1_epi8((char)M);
    return (ubytes64){ _mm256_and_si256(shift ? _mm256_srli_epi16(v.a, shift) : v.a, m),
                       _mm256_and_si256(shift ? _mm256_srli_epi16(v.b, shift) : v.b, m) };
}
#elif defined(NN_NEON)
typedef struct { uint8x16_t a, b, c, d; } ubytes64;
static inline ubytes64 ld64u(const uint8_t *p) {
    return (ubytes64){ vld1q_u8(p), vld1q_u8(p + 16), vld1q_u8(p + 32), vld1q_u8(p + 48) };
}
static inline ubytes64 plane64(ubytes64 v, const int shift, const int M) {
    const int8x16_t s = vdupq_n_s8((int8_t)-shift);
    const uint8x16_t m = vdupq_n_u8((uint8_t)M);
    return (ubytes64){ vandq_u8(vshlq_u8(v.a, s), m), vandq_u8(vshlq_u8(v.b, s), m),
                       vandq_u8(vshlq_u8(v.c, s), m), vandq_u8(vshlq_u8(v.d, s), m) };
}
#else
typedef v16u32 ubytes64;
static inline ubytes64 ld64u(const uint8_t *p) { v16u32 v; __builtin_memcpy(&v, p, 64); return v; }
static inline ubytes64 plane64(ubytes64 v, const int shift, const int M) {
    return (v >> shift) & ((uint32_t)M * 0x01010101u);
}
#endif
/* dp4u, its weights in registers */
static inline ilanes16 dp4u64(ilanes16 acc, ubytes64 w, uint32_t x4) {
#if defined(NN_NEON)
    const int8x16_t x = vreinterpretq_s8_u32(vdupq_n_u32(x4));
    return (ilanes16){ sdot4(acc.a, vreinterpretq_s8_u8(w.a), x), sdot4(acc.b, vreinterpretq_s8_u8(w.b), x),
                       sdot4(acc.c, vreinterpretq_s8_u8(w.c), x), sdot4(acc.d, vreinterpretq_s8_u8(w.d), x) };
#else
    uint8_t b[64];
    __builtin_memcpy(b, &w, 64);
    return dp4u(acc, b, x4);
#endif
}

/* How many tiles and input rows go through the registers at once: CODE_TR tiles for a batch, whose rows go
 * CODE_ROWS at a time; CODE_T1 for one row */
#define CODE_ROWS 4
#if defined(__AVX512BW__)
#define CODE_TR 4
#define CODE_T1 8
#else
#define CODE_TR 1
#define CODE_T1 4
#endif
#define CODE_INLINE static inline __attribute__((always_inline))
#if defined(__x86_64__) || defined(__aarch64__)
#define CODE_UNROLL _Pragma("GCC unroll 8")
#else
#define CODE_UNROLL   /* (it keeps the sums in vector registers; clang refuses it for a CPU without any: riscv64) */
#endif

/* nt tiles × nr input rows: o[(r·nt + t)·16 + j] = Σ over the inputs of row j of tile t's planes (B bits each, from bit
 * `at` of the byte on, S of them a byte) · the input codes */
CODE_INLINE void code_dots(const int nt, const int nr, const int B, const int S, const int at, const uint8_t *W,
                           size_t tb, const int8_t *x, int d_in, int32_t *o) {
    ilanes16 acc[CODE_T1][CODE_ROWS];
    CODE_UNROLL for (int t = 0; t < nt; t++) CODE_UNROLL for (int r = 0; r < nr; r++) acc[t][r] = splat16i(0);
    for (int k = 0; k < d_in / (4 * S); k++) {
        ubytes64 v[CODE_T1];
        CODE_UNROLL for (int t = 0; t < nt; t++) v[t] = ld64u(W + (size_t)t * tb + (size_t)k * 64);
        CODE_UNROLL for (int s = 0; s < S; s++) {
            ubytes64 w[CODE_T1];
            CODE_UNROLL for (int t = 0; t < nt; t++) w[t] = plane64(v[t], at + B * s, (1 << B) - 1);
            CODE_UNROLL for (int r = 0; r < nr; r++) {
                const uint32_t x4 = rd32((const uint8_t *)x + (size_t)r * d_in + (size_t)(k * S + s) * 4);
                CODE_UNROLL for (int t = 0; t < nt; t++) acc[t][r] = dp4u64(acc[t][r], w[t], x4);
            }
        }
    }
    CODE_UNROLL for (int r = 0; r < nr; r++)
        CODE_UNROLL for (int t = 0; t < nt; t++) __builtin_memcpy(o + (r * nt + t) * 16, &acc[t][r], 64);
}

/* sums → one row's outputs from weight row j on: y = (sum − offset · Σ codes) · m[j] — the true sum, exact in
 * 32 bits, rounded to a float (which holds whole numbers exactly to 2^24 only), times m[j] — then, where the output has codes, y's code at q and code · f at out; else y · f at out */
CODE_INLINE void code_out(const struct nn_codes_linear *a, int row, int j, int n, const int32_t *o, int32_t offset) {
    const float *m = a->m + j;
    const size_t at = (size_t)row * a->d_out + j;
    float y[CODE_T1 * 16];
    for (int i = 0; i < n; i++) y[i] = (float)(o[i] - offset) * m[i];
    if (a->round) {
        int32_t c[CODE_T1 * 16];
        for (int i = 0; i < n; i++) c[i] = code_of(y[i]);
        if (a->q) for (int i = 0; i < n; i++) a->q[at + i] = (int8_t)c[i];
        for (int i = 0; i < n; i++) y[i] = (float)c[i];
    }
    if (a->out) for (int i = 0; i < n; i++) a->out[at + i] = canon(y[i] * a->f);
}

/* tiles b … b + nt − 1 for input rows r … r + nr − 1 */
CODE_INLINE void code_block(const struct nn_codes_linear *a, const int bits, int b, const int nt, int r, const int nr) {
    const size_t tb = (size_t)a->d_in * 2 * bits;
    const uint8_t *W = a->W + (size_t)b * tb;
    const int8_t *x = a->x + (size_t)r * a->d_in;
    const int n = nt * 16, half = 1 << (bits - 1);
    int32_t o[CODE_T1 * CODE_ROWS * 16];
    if (bits < 8) code_dots(nt, nr, bits, 8 / bits, 0, W, tb, x, a->d_in, o);
    else {
        int32_t hi[CODE_T1 * CODE_ROWS * 16];
        code_dots(nt, nr, 4, 1, 0, W, tb, x, a->d_in, o);
        code_dots(nt, nr, 4, 1, 4, W, tb, x, a->d_in, hi);
        for (int i = 0; i < n * nr; i++) o[i] += 16 * hi[i];
    }
    if (bits == 2 && nr == 2 && a->wide) {   /* (the high and the low byte of one row; exact: kernels.lua bounds d_in) */
        for (int i = 0; i < n; i++) o[i] = o[i] * 256 + o[n + i];
        code_out(a, 0, b * 16, n, o, half * (a->sum[0] * 256 + a->sum[1]));
        return;
    }
    CODE_UNROLL for (int q = 0; q < nr; q++) code_out(a, r + q, b * 16, n, o + q * n, half * a->sum[r + q]);
}
CODE_INLINE void code_tiles(const struct nn_codes_linear *a, const int bits, int b, const int nt) {
    int r = 0;
    for (; r + CODE_ROWS <= a->rows; r += CODE_ROWS) code_block(a, bits, b, nt, r, CODE_ROWS);
    if (r + 2 <= a->rows) { code_block(a, bits, b, nt, r, 2); r += 2; }
    if (r < a->rows) code_block(a, bits, b, nt, r, 1);
}
CODE_INLINE void code_range(const struct nn_codes_linear *a, const int bits, int b0, int b1) {
    int b = b0;
    if (a->rows == 1) for (; b + CODE_T1 <= b1; b += CODE_T1) code_block(a, bits, b, CODE_T1, 0, 1);
    for (; b + CODE_TR <= b1; b += CODE_TR) code_tiles(a, bits, b, CODE_TR);
    if (CODE_TR > 1) for (; b < b1; b++) code_tiles(a, bits, b, 1);
}
static void code_range2(const struct nn_codes_linear *a, int b0, int b1) { code_range(a, 2, b0, b1); }
static void code_range4(const struct nn_codes_linear *a, int b0, int b1) { code_range(a, 4, b0, b1); }
static void code_range8(const struct nn_codes_linear *a, int b0, int b1) { code_range(a, 8, b0, b1); }

/* the tiles over the pool, in groups of 4 (CODE_TR's, and half of CODE_T1's on AVX-512) */
#define CODE_GROUP 4
struct code_linear_job { const struct nn_codes_linear *a; int tiles, groups, nchunks; };
static void code_linear_chunk(const void *ctx, int c, int self) {
    (void)self;
    const struct code_linear_job *j = (const struct code_linear_job *)ctx;
    const int b0 = (int)((int64_t)j->groups * c / j->nchunks) * CODE_GROUP;
    const int e = (int)((int64_t)j->groups * (c + 1) / j->nchunks) * CODE_GROUP, b1 = e < j->tiles ? e : j->tiles;
    if (j->a->bits == 2) code_range2(j->a, b0, b1);
    else if (j->a->bits == 4) code_range4(j->a, b0, b1);
    else code_range8(j->a, b0, b1);
}
void nn_codes_linear(const struct nn_codes_linear *a) {
    const int tiles = a->d_out / 16, groups = (tiles + CODE_GROUP - 1) / CODE_GROUP;
    int nchunks = pool.want * LIN_CHUNKS;
    if (nchunks > groups) nchunks = groups;
    if (pool.want <= 1 || (double)a->rows * a->d_in * a->d_out < LIN_MIN_WORK) nchunks = groups > 0;
    const struct code_linear_job j = { a, tiles, groups, nchunks };
    pool_run(code_linear_chunk, &j, nchunks);
}

/* One row of n weight codes as floats: out[i] = (its code) · scale, or that added to out[i]. Its groups of 4 bytes are
 * `stride` bytes apart: 64 in a tile (the word table, W + 4·(row % 16) in its tile), 4 where a row lies on its own. */
void nn_codes_row(const uint8_t *W, int stride, int bits, int n, float scale, int add, float *out) {
    const int S = 8 / bits, M = (1 << bits) - 1, half = 1 << (bits - 1);
    for (int i = 0; i < n; i += 4 * S, W += stride)
        for (int s = 0; s < S; s++)
            for (int j = 0; j < 4; j++) {
                const float v = (float)(((W[j] >> (bits * s)) & M) - half) * scale;
                float *o = out + i + 4 * s + j;
                *o = canon(add ? *o + v : v);
            }
}

/* x = x · s, n values */
struct scale_job { float *x; float s; };
static void scale_range(const void *ctx, int i0, int i1) {
    const struct scale_job *a = (const struct scale_job *)ctx;
    for (int i = i0; i < i1; i++) a->x[i] = canon(a->x[i] * a->s);
}
void nn_scale(float *x, int n, float s) {
    const struct scale_job a = { x, s };
    rows_par(scale_range, &a, n, 1);
}
