/* delta.h — a gated delta net's operations, the layers of Qwen3.5 that are not attention (plan 20.2): part of nnkern.c,
 * which includes it once. Such a layer carries a state from token to token instead of a cache of every token, so the
 * tokens of a prompt are computed one after the other inside a call, and a prompt in one call or in several gives the
 * same bits. Everything is what llama.cpp computes (ggml-cpu/ops.cpp: ssm_conv, gated_delta_net, the unary operations;
 * models/delta-net-base.cpp, models/qwen35.cpp), bit for bit, checked against ggml by eval/nn/kern_check.c. */

/* GATE: x = x · sigmoid(g), n values, sigmoid(g) = 1 / (1 + expf(−g)) by libm's expf, as ggml's unary operation. Runs of
 * values over the pool from GATE_MIN of them. */
#ifndef GATE_MIN
#define GATE_MIN 1024
#endif
static inline float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
struct gate { float *x; const float *g; };
static void gate_range(const void *ctx, int i0, int i1) {
    const struct gate *a = (const struct gate *)ctx;
    for (int i = i0; i < i1; i++) a->x[i] = canon(a->x[i] * sigmoid(a->g[i]));
}
void nn_gate(float *x, const float *g, int n) {
    const struct gate a = { x, g };
    rows_par_min(gate_range, &a, n, 1, GATE_MIN);
}

/* CONV: a short convolution along the rows, each of the width channels on its own: out[r][c] = Σ_j in[r + j][c] ·
 * w[j][c], j < taps, where in is the taps − 1 rows before the first and then the rows themselves. GCC compiled
 * ggml_compute_forward_ssm_conv's sum as it did the rest of its dot (dot_f32f): products rounded and added in order, the
 * last taps mod 4 fused — so the 4 taps of the models there are, none. Rows over the pool. */
struct taps { const float *in, *w; float *out; int width, taps; };
static void taps_rows(const void *ctx, int r0, int r1) {
    const struct taps *a = (const struct taps *)ctx;
    const int width = a->width, taps = a->taps, fused = taps & ~3;
    for (int r = r0; r < r1; r++) {
        float *restrict out = a->out + (size_t)r * width;
        for (int c = 0; c < width; c++) out[c] = 0.0f;
        for (int j = 0; j < taps; j++) {
            const float *restrict x = a->in + (size_t)(r + j) * width, *restrict w = a->w + (size_t)j * width;
            if (j < fused) for (int c = 0; c < width; c++) out[c] = out[c] + x[c] * w[c];
            else for (int c = 0; c < width; c++) out[c] = FMA(x[c], w[c], out[c]);
        }
        for (int c = 0; c < width; c++) out[c] = canon(out[c]);
    }
}
void nn_conv(const float *in, int rows, int width, const float *w, int taps, float *out) {
    const struct taps a = { in, w, out, width, taps };
    rows_par(taps_rows, &a, rows, width);
}

/* DELTA_GATES: what a token does to each head's state, in place on rows of heads values: how much of it stays,
 * g = expf(softplus(g + dt) · a), and how much of the correction is written, b = sigmoid(b). softplus(v) = v above 20,
 * else logf(1 + expf(v)) (libm's, as ggml). */
struct delta_gates { float *g, *b; const float *dt, *a; int heads; };
static void delta_gate_rows(const void *ctx, int r0, int r1) {
    const struct delta_gates *p = (const struct delta_gates *)ctx;
    for (int r = r0; r < r1; r++) {
        float *g = p->g + (size_t)r * p->heads, *b = p->b + (size_t)r * p->heads;
        for (int h = 0; h < p->heads; h++) {
            const float v = g[h] + p->dt[h];
            const float plus = v > 20.0f ? v : logf(1.0f + expf(v));
            g[h] = canon(expf(plus * p->a[h]));
            b[h] = canon(sigmoid(b[h]));
        }
    }
}
void nn_delta_gates(float *g, float *b, int rows, int heads, const float *dt, const float *a) {
    const struct delta_gates p = { g, b, dt, a, heads };
    rows_par_min(delta_gate_rows, &p, rows, 3 * heads, GATE_MIN);
}

/* DELTA (ggml's gated_delta_net): every head has a state S of n × n floats, kept transposed as ggml keeps it. For each
 * token, with the head's q, k (of head h mod kheads, scaled to length 1 first: below), v, g and b:
 *     S = S · g;   d = (v − S k) · b;   S = S + d kᵀ;   out = S q / √n
 * S k and S q are ggml_vec_dot_f32s over a row of S (dot_f32f's lanes and rest), S + d kᵀ its ggml_vec_mad_f32 (fused).
 * llama.cpp does each of the four for the whole state before the next, token by token. But row j of S meets only v[j]
 * and itself: so here a row takes its four steps, two at a time, for DELTA_RUN tokens before the next row — the same
 * operations on the same values, hence the same bits, with the row in the first cache instead of the state (64 KB a
 * head of 128) read and written four times a token. Rows of S over the pool, whole ones, so any number of threads gives
 * the same bits.
 * The rows of S are not made canon: Lua never reads them, and what comes of a NaN in them is canon in out. */
#ifndef DELTA_RUN
#define DELTA_RUN 16
#endif
static inline __attribute__((always_inline)) void delta_row(const struct nn_delta *a, int h, int j, int t0, int t1,
                                                            const int n, float scale) {
    const int np = n & ~63, fused = n - ((n - np) & 3);
    const size_t width = (size_t)(2 * a->kheads + a->heads) * n;
    float *restrict m = a->S + ((size_t)h * n + j) * n;
    for (int t = t0; t < t1; t++) {
        const float *row = a->x + (size_t)t * width;
        const float *restrict q = row + (size_t)(h % a->kheads) * n, *restrict k = q + (size_t)a->kheads * n;
        const float v = row[(size_t)(2 * a->kheads + h) * n + j];
        const float g = a->g[(size_t)t * a->heads + h], b = a->b[(size_t)t * a->heads + h];
        float sk = 0.0f, sq = 0.0f;
        if (np > 0) {
            LANES64_INIT;
            for (int i = 0; i < np; i += 64) {
                const lanes16 m0 = scale16(ld16f(m + i), g), m1 = scale16(ld16f(m + i + 16), g);
                const lanes16 m2 = scale16(ld16f(m + i + 32), g), m3 = scale16(ld16f(m + i + 48), g);
                st16f(m + i, m0); st16f(m + i + 16, m1); st16f(m + i + 32, m2); st16f(m + i + 48, m3);
                s0 = fma16(m0, ld16f(k + i), s0); s1 = fma16(m1, ld16f(k + i + 16), s1);
                s2 = fma16(m2, ld16f(k + i + 32), s2); s3 = fma16(m3, ld16f(k + i + 48), s3);
            }
            sk = reduce64v(s0, s1, s2, s3);
        }
        for (int i = np; i < n; i++) m[i] = m[i] * g;
        for (int i = np; i < fused; i++) sk = sk + m[i] * k[i];
        for (int i = fused; i < n; i++) sk = FMA(m[i], k[i], sk);
        const float d = 0.0f + (v - sk) * b;   /* (a −0 is +0 in every build, as splat16 makes it) */
        if (np > 0) {
            const lanes16 dv = splat16(d);
            LANES64_INIT;
            for (int i = 0; i < np; i += 64) {
                const lanes16 m0 = fma16(ld16f(k + i), dv, ld16f(m + i));
                const lanes16 m1 = fma16(ld16f(k + i + 16), dv, ld16f(m + i + 16));
                const lanes16 m2 = fma16(ld16f(k + i + 32), dv, ld16f(m + i + 32));
                const lanes16 m3 = fma16(ld16f(k + i + 48), dv, ld16f(m + i + 48));
                st16f(m + i, m0); st16f(m + i + 16, m1); st16f(m + i + 32, m2); st16f(m + i + 48, m3);
                s0 = fma16(m0, ld16f(q + i), s0); s1 = fma16(m1, ld16f(q + i + 16), s1);
                s2 = fma16(m2, ld16f(q + i + 32), s2); s3 = fma16(m3, ld16f(q + i + 48), s3);
            }
            sq = reduce64v(s0, s1, s2, s3);
        }
        for (int i = np; i < n; i++) m[i] = FMA(k[i], d, m[i]);
        for (int i = np; i < fused; i++) sq = sq + m[i] * q[i];
        for (int i = fused; i < n; i++) sq = FMA(m[i], q[i], sq);
        a->out[((size_t)t * a->heads + h) * n + j] = canon(sq * scale);
    }
}
static void delta_rows(const void *ctx, int r0, int r1) {   /* (rows of S: head · n + j) */
    const struct nn_delta *a = (const struct nn_delta *)ctx;
    const int n = a->n;
    const float scale = 1.0f / sqrtf((float)n);
    for (int t0 = 0; t0 < a->rows; t0 += DELTA_RUN) {
        const int t1 = t0 + DELTA_RUN < a->rows ? t0 + DELTA_RUN : a->rows;
        for (int r = r0; r < r1; r++) {
            if (n == 128) delta_row(a, r / n, r % n, t0, t1, 128, scale);   /* (every model there is: unrolled) */
            else delta_row(a, r / n, r % n, t0, t1, n, scale);
        }
    }
}
/* q and k first, in place: ggml's rms norm with eps / n, then · 1/√n — each head's q or k over its length (rms_rows'
 * arithmetic with every weight 1/√n) */
static void delta_norm(const void *ctx, int r0, int r1) {
    const struct nn_delta *a = (const struct nn_delta *)ctx;
    const int n = a->n;
    const float inv = 1.0f / sqrtf((float)n), eps = a->eps / (float)n;
    for (int r = r0; r < r1; r++) {
        float *x = a->x + (size_t)r * (2 * a->kheads + a->heads) * n;
        for (int h = 0; h < 2 * a->kheads; h++, x += n) {
            const float s = rms_scale(x, n, eps);
            for (int i = 0; i < n; i++) x[i] = canon((x[i] * s) * inv);
        }
    }
}
void nn_delta(const struct nn_delta *a) {
    rows_par(delta_norm, a, a->rows, 2 * a->kheads * a->n);
    rows_par(delta_rows, a, a->heads * a->n, a->n * (a->rows < DELTA_RUN ? a->rows : DELTA_RUN));
}
