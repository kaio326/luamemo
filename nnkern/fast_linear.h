/* nnkern/fast_linear.h — Q8_0, Q5_0, Q4_0 and IQ4_NL weights over Q8_0 input the way arm64 computes them best (plan
 * 7.14); a part of nnkern.c, included there where NN_FAST. nn_exact(1) takes the exact kernels instead.
 *
 * The exact kernels keep x86's 8 float lanes an output, so for a block's 32 products they make 8 integers into floats
 * and add 8 times. Here a block's 32 products are one integer, one conversion, one fused multiply-add: an output is
 * Σ over blocks of (float)isum · (dw · dx), summed in one lane (a batch) or four (a row). The integers are the exact
 * kernels' own; only the floats are added in another order, so an output differs from the exact one by rounding.
 * Any split of the work gives the same bits: an output's operations depend on its input row, its weight row and
 * whether the call has one input row or more, never on its place in a tile or on the thread.
 *
 *   a batch   tiles of FQ_WR weight rows × FQ_XR input rows, both packed FQ_CHUNK blocks at a time so that the
 *             instruction finds its operands side by side: SMMLA (i8mm: 2 × 2 sums of 8 products) or SDOT by lane
 *   one row   a generation step: one weight row after another, so memory is read as one stream; four blocks' integers
 *             joined before one conversion */
#define FQ_WR 8
#define FQ_XR 4
#define FQ_CHUNK 32     /* blocks packed at a time: the weights' 8 KB and the input's 64 KB stay near */
#define FQ_ROWS 64      /* input rows of a pass over the weights, a multiple of FQ_XR */
#define FQ_OUTS 256     /* weight rows of a pass, a multiple of FQ_WR: their sums are on the stack */
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define FQ_GRAIN 8      /* a row's values side by side in a pack: SMMLA's 8 */
#else
#define FQ_GRAIN 4      /* SDOT's 4 */
#endif
_Static_assert(FQ_WR == 8 && FQ_XR == 4 && FQ_ROWS % FQ_XR == 0 && FQ_OUTS % FQ_WR == 0,
               "fq_weave, fq_tile and fq_store are written for 8 weight rows and 4 input rows");
/* weights: grain g of row m at q[b][FQ_WR·FQ_GRAIN·g + FQ_GRAIN·m] */
struct fq_weights { int8_t q[FQ_CHUNK][FQ_WR * QK8_0]; float d[FQ_CHUNK][FQ_WR]; };
/* input: for SMMLA grain g of row r at q[b][FQ_XR·8·g + 8·r] (rows in pairs); for SDOT, which picks its 4 values by
 * lane, each row's 32 values as they are, row r at q[b][32·r] */
struct fq_input { int8_t q[FQ_CHUNK][FQ_XR * QK8_0]; float d[FQ_CHUNK][FQ_XR]; };

/* nm ≤ FQ_WR weight rows of c blocks, ws bytes apart; in the rows past nm the last one again (their sums are not
 * stored) */
typedef void (*fq_pack_fn)(const uint8_t *w, size_t ws, int nm, int c, struct fq_weights *P);
/* 16 values (half a block) of 4 weight rows, into their places in the pack: o is where row 0's first grain goes */
static inline void fq_weave(int8_t *o, int8x16_t v0, int8x16_t v1, int8x16_t v2, int8x16_t v3) {
#if FQ_GRAIN == 8
    #define ROWS2(z, a, b) vreinterpretq_s8_s64(z(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)))
    vst1q_s8(o, ROWS2(vzip1q_s64, v0, v1));
    vst1q_s8(o + 16, ROWS2(vzip1q_s64, v2, v3));
    vst1q_s8(o + FQ_WR * 8, ROWS2(vzip2q_s64, v0, v1));
    vst1q_s8(o + FQ_WR * 8 + 16, ROWS2(vzip2q_s64, v2, v3));
    #undef ROWS2
#else
    #define ROWS2(z, a, b) z(vreinterpretq_s32_s8(a), vreinterpretq_s32_s8(b))
    const int32x4_t lo02 = ROWS2(vzip1q_s32, v0, v2), lo13 = ROWS2(vzip1q_s32, v1, v3);
    const int32x4_t hi02 = ROWS2(vzip2q_s32, v0, v2), hi13 = ROWS2(vzip2q_s32, v1, v3);
    vst1q_s8(o, vreinterpretq_s8_s32(vzip1q_s32(lo02, lo13)));
    vst1q_s8(o + FQ_WR * 4, vreinterpretq_s8_s32(vzip2q_s32(lo02, lo13)));
    vst1q_s8(o + FQ_WR * 8, vreinterpretq_s8_s32(vzip1q_s32(hi02, hi13)));
    vst1q_s8(o + FQ_WR * 12, vreinterpretq_s8_s32(vzip2q_s32(hi02, hi13)));
    #undef ROWS2
#endif
}
#define FQ_PACK(NAME, WBYTES, VALS)                                                                                 \
    static void fq_pack_##NAME(const uint8_t *w, size_t ws, int nm, int c, struct fq_weights *P) {                  \
        for (int m = 0; m < FQ_WR; m += 4) {                                                                        \
            const uint8_t *row[4];                                                                                  \
            for (int l = 0; l < 4; l++) row[l] = w + (size_t)(m + l < nm ? m + l : nm - 1) * ws;                    \
            for (int b = 0; b < c; b++) {                                                                           \
                bytes32 v[4];                                                                                       \
                _Pragma("GCC unroll 4") for (int l = 0; l < 4; l++) {                                               \
                    const uint8_t *wb = row[l] + (size_t)b * (WBYTES);                                              \
                    v[l] = VALS(wb);                                                                                \
                    P->d[b][m + l] = f16s(wb);                                                                      \
                }                                                                                                   \
                int8_t *o = P->q[b] + FQ_GRAIN * m;                                                                 \
                fq_weave(o, v[0].lo, v[1].lo, v[2].lo, v[3].lo);                                                    \
                fq_weave(o + FQ_WR * 16, v[0].hi, v[1].hi, v[2].hi, v[3].hi);                                       \
            }                                                                                                       \
        }                                                                                                           \
    }
/* nr ≤ FQ_XR input rows of c blocks, xs bytes apart; the rows past nr are 0 */
static void fq_pack_input(const uint8_t *x, size_t xs, int nr, int c, struct fq_input *X) {
    if (nr < FQ_XR) __builtin_memset(X, 0, sizeof *X);
    for (int r = 0; r < nr; r++)
        for (int b = 0; b < c; b++) {
            const uint8_t *xb = x + (size_t)r * xs + (size_t)b * Q8_0_BYTES;
            X->d[b][r] = f16s(xb);
#if FQ_GRAIN == 8
            for (int g = 0; g < 4; g++) __builtin_memcpy(X->q[b] + FQ_XR * 8 * g + 8 * r, xb + 2 + 8 * g, 8);
#else
            __builtin_memcpy(X->q[b] + QK8_0 * r, xb + 2, QK8_0);
#endif
        }
}

/* sums[…] += the FQ_WR × FQ_XR outputs' next c blocks, in the order f holds them; fq_store puts them in place */
static inline void fq_tile(const struct fq_weights *P, const struct fq_input *X, int c, float *sums) {
    float32x4_t f[8];
    _Pragma("GCC unroll 8") for (int i = 0; i < 8; i++) f[i] = vld1q_f32(sums + 4 * i);
#if FQ_GRAIN == 8
    /* f[4p + m]: input rows 2p, 2p + 1 against weight rows 2m, 2m + 1: x0·w0, x0·w1, x1·w0, x1·w1 */
    for (int b = 0; b < c; b++) {
        const int8_t *w = P->q[b], *x = X->q[b];
        int32x4_t s[8];
        _Pragma("GCC unroll 8") for (int i = 0; i < 8; i++) s[i] = vdupq_n_s32(0);
        _Pragma("GCC unroll 4") for (int g = 0; g < 4; g++) {
            const int8x16_t x0 = vld1q_s8(x + 32 * g), x1 = vld1q_s8(x + 32 * g + 16);
            _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) {
                const int8x16_t wv = vld1q_s8(w + 64 * g + 16 * m);
                s[m] = vmmlaq_s32(s[m], x0, wv);
                s[4 + m] = vmmlaq_s32(s[4 + m], x1, wv);
            }
        }
        const float32x4_t dx = vld1q_f32(X->d[b]), dx0 = vzip1q_f32(dx, dx), dx1 = vzip2q_f32(dx, dx);
        _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) {
            const float32x2_t d2 = vld1_f32(P->d[b] + 2 * m);
            const float32x4_t dw = vcombine_f32(d2, d2);
            f[m] = vfmaq_f32(f[m], vcvtq_f32_s32(s[m]), vmulq_f32(dw, dx0));
            f[4 + m] = vfmaq_f32(f[4 + m], vcvtq_f32_s32(s[4 + m]), vmulq_f32(dw, dx1));
        }
    }
#else
    /* f[2r + h]: input row r against weight rows 4h … 4h + 3 */
    for (int b = 0; b < c; b++) {
        const int8_t *w = P->q[b], *x = X->q[b];
        int32x4_t s[8];
        _Pragma("GCC unroll 8") for (int i = 0; i < 8; i++) s[i] = vdupq_n_s32(0);
        _Pragma("GCC unroll 2") for (int h = 0; h < 2; h++) {
            const int8x16_t x0 = vld1q_s8(x + 16 * h), x1 = vld1q_s8(x + 32 + 16 * h),
                            x2 = vld1q_s8(x + 64 + 16 * h), x3 = vld1q_s8(x + 96 + 16 * h);
#define FQ_STEP(l) do {                                                                                             \
            const int8x16_t wa = vld1q_s8(w + 128 * h + 32 * (l)), wb = vld1q_s8(w + 128 * h + 32 * (l) + 16);      \
            s[0] = vdotq_laneq_s32(s[0], wa, x0, l); s[1] = vdotq_laneq_s32(s[1], wb, x0, l);                       \
            s[2] = vdotq_laneq_s32(s[2], wa, x1, l); s[3] = vdotq_laneq_s32(s[3], wb, x1, l);                       \
            s[4] = vdotq_laneq_s32(s[4], wa, x2, l); s[5] = vdotq_laneq_s32(s[5], wb, x2, l);                       \
            s[6] = vdotq_laneq_s32(s[6], wa, x3, l); s[7] = vdotq_laneq_s32(s[7], wb, x3, l); } while (0)
            FQ_STEP(0); FQ_STEP(1); FQ_STEP(2); FQ_STEP(3);
#undef FQ_STEP
        }
        const float32x4_t dx = vld1q_f32(X->d[b]), da = vld1q_f32(P->d[b]), db = vld1q_f32(P->d[b] + 4);
#define FQ_ADD(r) do {                                                                                              \
        f[2 * (r)] = vfmaq_f32(f[2 * (r)], vcvtq_f32_s32(s[2 * (r)]), vmulq_laneq_f32(da, dx, r));                  \
        f[2 * (r) + 1] = vfmaq_f32(f[2 * (r) + 1], vcvtq_f32_s32(s[2 * (r) + 1]), vmulq_laneq_f32(db, dx, r));      \
        } while (0)
        FQ_ADD(0); FQ_ADD(1); FQ_ADD(2); FQ_ADD(3);
#undef FQ_ADD
    }
#endif
    _Pragma("GCC unroll 8") for (int i = 0; i < 8; i++) vst1q_f32(sums + 4 * i, f[i]);
}
/* a tile's outputs: its first nr input rows × nm weight rows, at o, rows d_out apart; bias (NULL: none) is the tile's
 * first weight row's */
static inline void fq_store(const float *sums, int nr, int nm, const float *bias, float *o, int d_out) {
    float tb[FQ_WR] = { 0 };
    if (bias && nm < FQ_WR) {
        __builtin_memcpy(tb, bias, 4 * (size_t)nm);
        bias = tb;
    }
    for (int r = 0; r < nr; r++, o += d_out) {
        float32x4_t s[2];
#if FQ_GRAIN == 8
        const float *f = sums + 16 * (r / 2);    /* (rows 2p, 2p + 1 share fq_tile's f[4p … 4p + 3], in halves) */
        for (int h = 0; h < 2; h++) {
            const float64x2_t a = vreinterpretq_f64_f32(vld1q_f32(f + 8 * h));
            const float64x2_t b = vreinterpretq_f64_f32(vld1q_f32(f + 8 * h + 4));
            s[h] = vreinterpretq_f32_f64(r % 2 ? vzip2q_f64(a, b) : vzip1q_f64(a, b));
        }
#else
        for (int h = 0; h < 2; h++) s[h] = vld1q_f32(sums + FQ_WR * r + 4 * h);
#endif
        float t[FQ_WR];
        float *y = nm < FQ_WR ? t : o;
        for (int h = 0; h < 2; h++) vst1q_f32(y + 4 * h, canon4(bias ? vaddq_f32(s[h], vld1q_f32(bias + 4 * h)) : s[h]));
        if (nm < FQ_WR) __builtin_memcpy(o, t, 4 * (size_t)nm);
    }
}
/* weight rows j0 … j1 − 1 of wbytes a block against every input row */
static void fq_batch(const struct lin *a, int j0, int j1, size_t wbytes, fq_pack_fn pack) {
    LIN_UNPACK;
    const int nb = d_in / QK8_0;
    const size_t xs = (size_t)nb * Q8_0_BYTES, ws = (size_t)nb * wbytes;
    struct fq_weights P;
    struct fq_input X[FQ_ROWS / FQ_XR];
    float sums[FQ_OUTS / FQ_WR][FQ_ROWS / FQ_XR][FQ_WR * FQ_XR];
    for (int ja = j0; ja < j1; ja += FQ_OUTS) {
        const int je = ja + FQ_OUTS < j1 ? ja + FQ_OUTS : j1, nj = (je - ja + FQ_WR - 1) / FQ_WR;
        for (int ra = 0; ra < rows; ra += FQ_ROWS) {
            const int re = ra + FQ_ROWS < rows ? ra + FQ_ROWS : rows, nr = (re - ra + FQ_XR - 1) / FQ_XR;
            for (int u = 0; u < nj; u++) __builtin_memset(sums[u], 0, sizeof sums[u][0] * (size_t)nr);
            for (int b0 = 0; b0 < nb; b0 += FQ_CHUNK) {
                const int c = nb - b0 < FQ_CHUNK ? nb - b0 : FQ_CHUNK;
                for (int t = 0; t < nr; t++) {
                    const int r = ra + FQ_XR * t;
                    fq_pack_input((const uint8_t *)xq + (size_t)r * xs + (size_t)b0 * Q8_0_BYTES, xs,
                                  re - r < FQ_XR ? re - r : FQ_XR, c, &X[t]);
                }
                for (int u = 0; u < nj; u++) {
                    const int j = ja + FQ_WR * u;
                    pack((const uint8_t *)W + (size_t)j * ws + (size_t)b0 * wbytes, ws, je - j < FQ_WR ? je - j : FQ_WR,
                         c, &P);
                    for (int t = 0; t < nr; t++) fq_tile(&P, &X[t], c, sums[u][t]);
                }
            }
            for (int u = 0; u < nj; u++)
                for (int t = 0; t < nr; t++) {
                    const int r = ra + FQ_XR * t, j = ja + FQ_WR * u;
                    fq_store(sums[u][t], re - r < FQ_XR ? re - r : FQ_XR, je - j < FQ_WR ? je - j : FQ_WR,
                             bias ? bias + j : NULL, out + (size_t)r * d_out + j, d_out);
                }
        }
    }
}

/* FQ_LINEAR(NAME, WBYTES, VALS): lin_NAMEf (a batch) and lin_NAMEfr (one input row of up to Q8_ROW_MAX blocks: its
 * scales are made floats once; a longer row goes to lin_NAMEf) */
#define FQ_LINEAR(NAME, WBYTES, VALS)                                                                               \
    FQ_PACK(NAME, WBYTES, VALS)                                                                                     \
    static void lin_##NAME##f(const struct lin *a, int j0, int j1) { fq_batch(a, j0, j1, WBYTES, fq_pack_##NAME); } \
    static void lin_##NAME##fr(const struct lin *a, int j0, int j1) {                                               \
        LIN_UNPACK;                                                                                                 \
        (void)d_out;                                                                                                \
        const int nb = d_in / QK8_0;                                                                                \
        const uint8_t *x = (const uint8_t *)xq, *w = (const uint8_t *)W + (size_t)j0 * nb * (WBYTES);               \
        float dx[Q8_ROW_MAX];                                                                                       \
        for (int b = 0; b < nb; b++) dx[b] = f16s(x + (size_t)b * Q8_0_BYTES);                                      \
        for (int j = j0; j < j1; j++) {                                                                             \
            float32x4_t f = vdupq_n_f32(0);                                                                         \
            int b = 0;                                                                                              \
            for (; b + 4 <= nb; b += 4, w += 4 * (WBYTES)) {                                                        \
                int32x4_t s[4];                                                                                     \
                _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) {                                               \
                    const bytes32 v = VALS(w + m * (WBYTES)), y = ld32i(x + (size_t)(b + m) * Q8_0_BYTES + 2);      \
                    s[m] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v.lo, y.lo), v.hi, y.hi);                            \
                }                                                                                                   \
                uint16x4_t h = vdup_n_u16(0);                                                                       \
                h = vld1_lane_u16((const uint16_t *)(const void *)w, h, 0);                                         \
                h = vld1_lane_u16((const uint16_t *)(const void *)(w + (WBYTES)), h, 1);                            \
                h = vld1_lane_u16((const uint16_t *)(const void *)(w + 2 * (WBYTES)), h, 2);                        \
                h = vld1_lane_u16((const uint16_t *)(const void *)(w + 3 * (WBYTES)), h, 3);                        \
                f = vfmaq_f32(f, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]))),         \
                              vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(h)), vld1q_f32(dx + b)));                 \
            }                                                                                                       \
            float s = vaddvq_f32(f);                                                                                \
            for (; b < nb; b++, w += (WBYTES)) {                                                                    \
                const bytes32 v = VALS(w), y = ld32i(x + (size_t)b * Q8_0_BYTES + 2);                               \
                const int32x4_t i = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v.lo, y.lo), v.hi, y.hi);                   \
                s = FMA((float)vaddvq_s32(i), f16s(w) * dx[b], s);                                                  \
            }                                                                                                       \
            out[j] = canon(bias ? s + bias[j] : s);                                                                 \
        }                                                                                                           \
    }
FQ_LINEAR(q8_0, Q8_0_BYTES, q8_0_values)
FQ_LINEAR(q5_0, Q5_0_BYTES, q5_0_values)
FQ_LINEAR(q4_0, Q4_0_BYTES, q4_0_values)
FQ_LINEAR(iq4_nl, IQ4_NL_BYTES, iq4_nl_values)
