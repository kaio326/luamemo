/* nnkern/fast_attn.h — a batch's attention the way arm64 computes it best (plan 7.14); a part of nnkern.c, included
 * there where NN_FAST. nn_exact(1) takes the exact code (attn_scores, attn_values) instead.
 *
 * For a block of FA_MIN_ROWS rows or more of a head of a multiple of 8 values, up to FA_HD. The exact code keeps the
 * 16 lanes a sum that x86's registers have; here
 *   K · q   FA_POS positions side by side, one lane a position: a score is one running sum over the head's values
 *   V · p   one register a sum, its lanes added at the end
 * A cache of halves (F16, and the V of a Q8_0 one) is computed in half arithmetic, 8 products an instruction, as
 * llama.cpp's ARM build does; its sums are widened to floats every 32 products (K · q) or 128 (V · p), so that few
 * roundings of a half add up — llama.cpp's are not. A term or a partial sum past a half's 65504 is infinite, as in
 * llama.cpp's ARM build. A cache of floats is computed in floats. A Q8_0 K keeps the exact scores.
 * Any split of the work gives the same bits: a block is computed by one thread, and which code computes it depends on
 * its own number of rows. Of K and V only the positions the block's last row sees are read. */
#define FA_MIN_ROWS 4
#define FA_HD 256
#define FA_POS 16
#define FA_WIDEN_KQ 32      /* products a lane sums as halves before they become floats: K · q */
#define FA_WIDEN_VP 128     /* positions: V · p (8 lanes, so 16 products each) */
_Static_assert(FA_POS == 16, "the scores' tiles and fa_transpose8 are written for 16 positions");
_Static_assert(FA_WIDEN_KQ % 8 == 0 && FA_WIDEN_VP % 8 == 0 && NN_KV_BLOCK % FA_WIDEN_VP == 0, "whole steps of 8");

static inline int fa_takes(const struct attn *a, int nb) {
    return a->fast && nb >= FA_MIN_ROWS && a->g.hd % 8 == 0 && a->g.hd <= FA_HD;
}
static inline float16x8_t fa_h8(const uint16_t *p) { return vreinterpretq_f16_u16(vld1q_u16(p)); }
/* n < 8 halves (n < 4 floats) at p, zeros past them; nothing past them is read */
static inline float16x8_t fa_h8_part(const void *p, int n) {
    uint16_t t[8] = { 0 };
    __builtin_memcpy(t, p, 2 * (size_t)n);
    return fa_h8(t);
}
static inline float32x4_t fa_f4_part(const void *p, int n) {
    float t[4] = { 0 };
    __builtin_memcpy(t, p, 4 * (size_t)n);
    return vld1q_f32(t);
}
/* n floats → halves, zeros after them up to a multiple of 8 */
static inline void fa_narrow(const float *f, int n, uint16_t *h) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        vst1q_u16(h + i, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(f + i)), vld1q_f32(f + i + 4))));
    if (i < n) {
        float t[8] = { 0 };
        __builtin_memcpy(t, f + i, 4 * (size_t)(n - i));
        vst1q_u16(h + i, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(t)), vld1q_f32(t + 4))));
    }
}
/* 8 rows of 8 halves at k, ks bytes apart, as columns at o, FA_POS halves apart */
static inline void fa_transpose8(const uint8_t *k, size_t ks, uint16_t *o) {
    uint16x8_t a[8];
    _Pragma("GCC unroll 8") for (int m = 0; m < 8; m++) a[m] = vld1q_u16((const uint16_t *)(const void *)(k + (size_t)m * ks));
    const uint16x8x2_t p0 = vtrnq_u16(a[0], a[1]), p1 = vtrnq_u16(a[2], a[3]);
    const uint16x8x2_t p2 = vtrnq_u16(a[4], a[5]), p3 = vtrnq_u16(a[6], a[7]);
    _Pragma("GCC unroll 2") for (int h = 0; h < 2; h++) {
        const uint32x4x2_t q0 = vtrnq_u32(vreinterpretq_u32_u16(p0.val[h]), vreinterpretq_u32_u16(p1.val[h]));
        const uint32x4x2_t q1 = vtrnq_u32(vreinterpretq_u32_u16(p2.val[h]), vreinterpretq_u32_u16(p3.val[h]));
        _Pragma("GCC unroll 2") for (int g = 0; g < 2; g++) {
            const uint64x2_t x = vreinterpretq_u64_u32(q0.val[g]), y = vreinterpretq_u64_u32(q1.val[g]);
            vst1q_u16(o + FA_POS * (h + 2 * g), vreinterpretq_u16_u64(vzip1q_u64(x, y)));
            vst1q_u16(o + FA_POS * (h + 2 * g + 4), vreinterpretq_u16_u64(vzip2q_u64(x, y)));
        }
    }
}
/* nj scores of one row, from 4 registers of 4 */
static inline void fa_put_scores(const float32x4_t *v, int nj, float *s) {
    float t[FA_POS];
    float *o = nj < FA_POS ? t : s;
    _Pragma("GCC unroll 4") for (int u = 0; u < 4; u++) vst1q_f32(o + 4 * u, canon4(v[u]));
    if (nj < FA_POS) __builtin_memcpy(s, t, 4 * (size_t)nj);
}

/* the head's K at positions j … j + FA_POS − 1; those from lim on are zeros, in tmp */
static inline const uint8_t *fa_keys(const struct attn_block *b, int j, int lim, uint8_t *tmp, size_t *ks) {
    const uint8_t *K = b->K + (size_t)j * b->ks;
    *ks = b->ks;
    if (lim - j >= FA_POS) return K;
    __builtin_memset(tmp, 0, FA_POS * b->kh);
    for (int l = 0; l < lim - j; l++) __builtin_memcpy(tmp + (size_t)l * b->kh, K + (size_t)l * b->ks, b->kh);
    *ks = b->kh;
    return tmp;
}
/* S = K · q in halves: 8 rows × 16 positions (rows past the block's: its row again, not stored) */
static void fa_scores_f16(const struct attn *a, const struct attn_block *b) {
    const int hd = a->g.hd, nb = b->nb, lim = ATTN_VIS(nb - 1);
    uint16_t T[FA_HD][FA_POS], q[NN_ATTN_BLOCK][FA_HD];
    for (int r = 0; r < nb; r++) fa_narrow(b->Q + (size_t)r * b->ys, hd, q[r]);
    for (int j = 0; j < lim; j += FA_POS) {
        uint8_t tmp[FA_POS * FA_HD * 2];
        size_t ks;
        const uint8_t *K = fa_keys(b, j, lim, tmp, &ks);
        for (int i = 0; i < hd; i += 8) {
            fa_transpose8(K + 2 * (size_t)i, ks, &T[i][0]);
            fa_transpose8(K + 8 * ks + 2 * (size_t)i, ks, &T[i][8]);
        }
        for (int r = 0; r < nb; r += 8) {
            const int nr = nb - r < 8 ? nb - r : 8;
            float32x4_t w[8][4];
            for (int m = 0; m < 8; m++) for (int u = 0; u < 4; u++) w[m][u] = vdupq_n_f32(0);
            for (int i0 = 0; i0 < hd; i0 += FA_WIDEN_KQ) {
                float16x8_t c[16];
                _Pragma("GCC unroll 16") for (int m = 0; m < 16; m++) c[m] = vdupq_n_f16(0);
                for (int i = i0; i < i0 + FA_WIDEN_KQ && i < hd; i += 8) {
                    float16x8_t v[8];
                    _Pragma("GCC unroll 8") for (int m = 0; m < 8; m++) v[m] = fa_h8(q[m < nr ? r + m : r] + i);
#define FA_STEP(l) do {                                                                                             \
                    const float16x8_t k0 = fa_h8(T[i + (l)]), k1 = fa_h8(T[i + (l)] + 8);                           \
                    _Pragma("GCC unroll 8") for (int m = 0; m < 8; m++) {                                           \
                        c[2 * m] = vfmaq_laneq_f16(c[2 * m], k0, v[m], l);                                          \
                        c[2 * m + 1] = vfmaq_laneq_f16(c[2 * m + 1], k1, v[m], l);                                  \
                    } } while (0)
                    FA_STEP(0); FA_STEP(1); FA_STEP(2); FA_STEP(3); FA_STEP(4); FA_STEP(5); FA_STEP(6); FA_STEP(7);
#undef FA_STEP
                }
                for (int m = 0; m < 8; m++)
                    for (int h = 0; h < 2; h++) {
                        w[m][2 * h] = vaddq_f32(w[m][2 * h], vcvt_f32_f16(vget_low_f16(c[2 * m + h])));
                        w[m][2 * h + 1] = vaddq_f32(w[m][2 * h + 1], vcvt_high_f32_f16(c[2 * m + h]));
                    }
            }
            for (int m = 0; m < nr; m++)
                fa_put_scores(w[m], lim - j < FA_POS ? lim - j : FA_POS, b->S + (size_t)(r + m) * a->g.npad + j);
        }
    }
}
/* the same in floats: 4 rows × 16 positions */
static void fa_scores_f32(const struct attn *a, const struct attn_block *b) {
    const int hd = a->g.hd, nb = b->nb, lim = ATTN_VIS(nb - 1);
    float T[FA_HD][FA_POS];
    for (int j = 0; j < lim; j += FA_POS) {
        uint8_t tmp[FA_POS * FA_HD * 4];
        size_t ks;
        const uint8_t *K = fa_keys(b, j, lim, tmp, &ks);
        for (int l = 0; l < FA_POS; l += 4)
            for (int i = 0; i < hd; i += 4) transpose4(K + (size_t)l * ks + 4 * (size_t)i, ks, &T[i][l]);
        for (int r = 0; r < nb; r += 4) {
            const int nr = nb - r < 4 ? nb - r : 4;
            const float *q[4];
            float32x4_t c[16];
            _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) q[m] = b->Q + (size_t)(m < nr ? r + m : r) * b->ys;
            _Pragma("GCC unroll 16") for (int m = 0; m < 16; m++) c[m] = vdupq_n_f32(0);
            for (int i = 0; i < hd; i += 4) {
                float32x4_t v[4];
                _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) v[m] = vld1q_f32(q[m] + i);
#define FA_STEP(l) do {                                                                                             \
                float32x4_t k[4];                                                                                   \
                _Pragma("GCC unroll 4") for (int u = 0; u < 4; u++) k[u] = vld1q_f32(T[i + (l)] + 4 * u);           \
                _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++)                                                 \
                    _Pragma("GCC unroll 4") for (int u = 0; u < 4; u++)                                             \
                        c[4 * m + u] = vfmaq_laneq_f32(c[4 * m + u], k[u], v[m], l); } while (0)
                FA_STEP(0); FA_STEP(1); FA_STEP(2); FA_STEP(3);
#undef FA_STEP
            }
            for (int m = 0; m < nr; m++)
                fa_put_scores(c + 4 * m, lim - j < FA_POS ? lim - j : FA_POS, b->S + (size_t)(r + m) * a->g.npad + j);
        }
    }
}

/* A = V · p in halves, for n positions of a block of V: 4 rows × 4 outputs. p: rows of NN_KV_BLOCK halves, zeros from
 * n up to a multiple of 8 (fa_narrow), nothing past that set or read; v: the first output's positions, the next
 * output's NN_KV_BLOCK halves on. Adds to y (rows ys apart). */
static inline void fa_values_f16(const uint16_t (*p)[NN_KV_BLOCK], const uint16_t *v, int n, int nb, float *y, int ys) {
    const int n8 = n & ~7;
    float16x8_t tail[4];
    if (n8 < n) for (int u = 0; u < 4; u++) tail[u] = fa_h8_part(v + u * NN_KV_BLOCK + n8, n - n8);
    for (int r = 0; r < nb; r += 4) {
        const int nr = nb - r < 4 ? nb - r : 4;
        float32x4_t o[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
        for (int i0 = 0; i0 < n; i0 += FA_WIDEN_VP) {
            float16x8_t c[16];
            _Pragma("GCC unroll 16") for (int m = 0; m < 16; m++) c[m] = vdupq_n_f16(0);
/* the rows' sums += the 4 outputs' registers T[0 … 3] times the rows' p at i */
#define FA_ADD(T) do {                                                                                              \
            _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) {                                                   \
                const float16x8_t pv = fa_h8(p[m < nr ? r + m : r] + i);                                            \
                _Pragma("GCC unroll 4") for (int u = 0; u < 4; u++) c[4 * m + u] = vfmaq_f16(c[4 * m + u], (T)[u], pv); \
            } } while (0)
            int i = i0;
            for (; i < i0 + FA_WIDEN_VP && i < n8; i += 8) {
                float16x8_t t[4];
                _Pragma("GCC unroll 4") for (int u = 0; u < 4; u++) t[u] = fa_h8(v + u * NN_KV_BLOCK + i);
                FA_ADD(t);
            }
            if (i == n8 && n8 < n && i < i0 + FA_WIDEN_VP) FA_ADD(tail);
#undef FA_ADD
            for (int m = 0; m < 4; m++) {
                float32x4_t s[4];
                for (int u = 0; u < 4; u++)
                    s[u] = vaddq_f32(vcvt_f32_f16(vget_low_f16(c[4 * m + u])), vcvt_high_f32_f16(c[4 * m + u]));
                o[m] = vaddq_f32(o[m], vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3])));
            }
        }
        for (int m = 0; m < nr; m++) vst1q_f32(y + (r + m) * ys, vaddq_f32(vld1q_f32(y + (r + m) * ys), o[m]));
    }
}
/* the same in floats; p: rows of ps floats, zeros from a row's own positions to n */
static inline void fa_values_f32(const float *p, size_t ps, const float *v, int n, int nb, float *y, int ys) {
    const int n4 = n & ~3;
    float32x4_t tail[4];
    if (n4 < n) for (int u = 0; u < 4; u++) tail[u] = fa_f4_part(v + u * NN_KV_BLOCK + n4, n - n4);
    for (int r = 0; r < nb; r += 4) {
        const int nr = nb - r < 4 ? nb - r : 4;
        const float *pr[4];
        float32x4_t c[16];
        _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) pr[m] = p + (size_t)(m < nr ? r + m : r) * ps;
        _Pragma("GCC unroll 16") for (int m = 0; m < 16; m++) c[m] = vdupq_n_f32(0);
/* the rows' sums += the 4 outputs' registers T[0 … 3] times the rows' P[0 … 3] */
#define FA_ADD(T, P)                                                                                                \
        _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++)                                                         \
            _Pragma("GCC unroll 4") for (int u = 0; u < 4; u++) c[4 * m + u] = vfmaq_f32(c[4 * m + u], (T)[u], (P)[m]);
        for (int i = 0; i < n4; i += 4) {
            float32x4_t t[4], q[4];
            _Pragma("GCC unroll 4") for (int u = 0; u < 4; u++) t[u] = vld1q_f32(v + u * NN_KV_BLOCK + i);
            _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) q[m] = vld1q_f32(pr[m] + i);
            FA_ADD(t, q)
        }
        if (n4 < n) {
            float32x4_t q[4];
            _Pragma("GCC unroll 4") for (int m = 0; m < 4; m++) q[m] = fa_f4_part(pr[m] + n4, n - n4);
            FA_ADD(tail, q)
        }
#undef FA_ADD
        for (int m = 0; m < nr; m++) {
            float *o = y + (r + m) * ys;
            const float32x4_t s = vpaddq_f32(vpaddq_f32(c[4 * m], c[4 * m + 1]), vpaddq_f32(c[4 * m + 2], c[4 * m + 3]));
            vst1q_f32(o, vaddq_f32(vld1q_f32(o), s));
        }
    }
}

static void fa_scores(const struct attn *a, const struct attn_block *b) {
    if (a->g.kv == NN_KV_Q8_0) attn_scores(a, b);
    else if (a->f16) fa_scores_f16(a, b);
    else fa_scores_f32(a, b);
}
static void fa_values(const struct attn *a, const struct attn_block *b) {
    const int hd = a->g.hd, npad = a->g.npad, nb = b->nb, ys = b->ys, lim = ATTN_VIS(nb - 1);
    ATTN_MASK(lim)
    for (int r = 0; r < nb; r++) __builtin_memset(b->A + (size_t)r * ys, 0, 4 * (size_t)hd);
    for (int j = 0; j < lim; j += NN_KV_BLOCK) {
        const int n = lim - j < NN_KV_BLOCK ? lim - j : NN_KV_BLOCK;
        const uint8_t *V = b->V + (size_t)(j / NN_KV_BLOCK) * b->bs;
        uint16_t p[NN_ATTN_BLOCK][NN_KV_BLOCK];
        if (a->f16) for (int r = 0; r < nb; r++) fa_narrow(b->S + (size_t)r * npad + j, n, p[r]);
        for (int d = 0; d < hd; d += 4) {
            const size_t at = (size_t)d * NN_KV_BLOCK;
            if (a->f16)
                fa_values_f16((const uint16_t (*)[NN_KV_BLOCK])p, (const uint16_t *)(const void *)V + at, n, nb, b->A + d, ys);
            else
                fa_values_f32(b->S + j, (size_t)npad, (const float *)(const void *)V + at, n, nb, b->A + d, ys);
        }
    }
    for (int r = 0; r < nb; r++)
        for (int d = 0; d < hd; d += 4) {
            float *o = b->A + (size_t)r * ys + d;
            vst1q_f32(o, canon4(vld1q_f32(o)));
        }
}
