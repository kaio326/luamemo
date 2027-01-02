/* pool_check.c — nnkern's thread pool (plan 7.3), compiled together with nnkern.c (-DNN_STATIC) by pool_check.sh,
 * also under ThreadSanitizer (--tsan) and AddressSanitizer (--asan). Exit 0 when every check holds; each check prints
 * a line.
 *   1. every nn_linear_* gives the same bytes with 2, 3, 4, 8 and 13 threads as with 1 (rows 1 … 9 and 16 … 40, d_out not a
 *      multiple of the chunk count; random bytes, NaNs included — the same code computes every output either way)
 *   2. 100,000 jobs in a row, the thread count changed now and then, never hang (a watchdog alarm fails the run)
 *   3. two OS threads calling at once both get the right answer (one runs serially)
 *   4. idle: every worker asleep after the spin window, and the process takes no CPU while it waits
 *   5. fork: the child starts with no workers, computes the same bytes with new ones, exits; the parent goes on
 *   6. the row runs (rows_par): nn_gelu (out of place and in place), nn_add and nn_rms_norm give the same bytes with
 *      2, 3, 4, 8 and 13 threads as with 1; GELU's first call made by two OS threads at once (its table filled once,
 *      under pthread_once) gives both the 1-thread answer
 *   7. nn_attention (each kind of cache, causal, with a window and not, 1 … 40 rows; its workers share one scratch
 *      buffer, a slot each), nn_store_v, nn_swiglu and nn_fwht give the same bytes with 2, 3, 4, 8 and 13 threads as
 *      with 1
 *   8. codes.h's kernels (codes and their sums and NaN count, the gates, the matmuls of 2-, 4- and 8-bit weights) and
 *      nn_scale the same way
 *   9. delta.h's kernels, nn_silu and nn_rope on halves the same way, the delta's state too
 *  10. exit with workers alive (returning from main: the destructor joins them)
 * All of it as the library ships; where that is the fast path (arm64: nnkern.h's nn_exact) 1 and 7 again on the exact
 * code.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "lin_types.h"   /* (nnkern.h, and every type and linear kernel as data) */

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 32); }
static void *rbytes(size_t n) {
    uint8_t *p = malloc(n ? n : 1);
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)rnd();
    return p;
}
/* a value from -2 to 2 */
static float small(void) { return (float)((int)(rnd() % 2001) - 1000) / 500.0f; }
static int failed;
static void report(const char *what, int ok) { printf("%-4s %s\n", ok ? "ok" : "FAIL", what); if (!ok) failed = 1; }
static double cpu_s(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* the thread counts whose bytes are compared with one thread's (checks 1, 6 and 7), and as the reports name them */
static const int COUNTS[] = { 2, 3, 4, 8, 13 };
#define N_COUNTS (sizeof COUNTS / sizeof COUNTS[0])
#define COUNTS_TEXT "2, 3, 4, 8, 13"

/* one random job of the linear kernel t; run_job returns out (rows · d_out floats) computed with `threads` threads */
struct job { const struct lin_type *t; int rows, d_in, d_out; void *x, *w; float *bias; };
static struct job make_job(const struct lin_type *t, int rows, int d_in, int d_out) {
    struct job j = { t, rows, d_in, d_out, NULL, NULL, NULL };
    j.x = rbytes(val_bytes(t->vec, (size_t)rows * d_in));
    j.w = rbytes(val_bytes(t->wtype, (size_t)d_out * d_in));
    if (rnd() % 2) { j.bias = malloc(sizeof(float) * d_out); for (int i = 0; i < d_out; i++) j.bias[i] = (float)(rnd() % 1000) / 7.0f; }
    return j;
}
static void do_job(const struct job *j, float *out) { j->t->fn(j->x, j->rows, j->d_in, j->w, j->d_out, j->bias, out); }
static float *run_job(const struct job *j, int threads) {
    nn_threads(threads);
    float *out = malloc(sizeof(float) * j->rows * j->d_out);
    do_job(j, out);
    return out;
}
static void free_job(struct job *j) { free(j->x); free(j->w); free(j->bias); }

/* ── 1 ── */
static void check_same_bits(void) {
    int differ = 0, jobs = 0;
    for (const struct lin_type *t = LIN_TYPES; t < LIN_TYPES + N_LIN_TYPES; t++)
        for (int k = 0; k < 6; k++) {
            /* (k 5: a batch of 16–40 rows, Q8_0 / Q5_0's outer product) */
            const int rows = k == 5 ? 16 + (int)(rnd() % 25) : 1 + (int)(rnd() % 9), d_in = 256 * (1 + (int)(rnd() % 3));
            const int d_out = t->gran * (1 + (int)(rnd() % (k < 3 ? 40 : 300)));
            struct job j = make_job(t, rows, d_in, d_out);
            float *ref = run_job(&j, 1);
            for (size_t c = 0; c < N_COUNTS; c++) {
                float *o = run_job(&j, COUNTS[c]);
                if (memcmp(o, ref, sizeof(float) * rows * d_out)) { differ++; printf("     differs: %s rows %d d_in %d d_out %d threads %d\n", t->name, rows, d_in, d_out, COUNTS[c]); }
                free(o);
            }
            free(ref); free_job(&j); jobs++;
        }
    char msg[160];
    snprintf(msg, sizeof msg, "same bytes with " COUNTS_TEXT " threads as with 1: %d jobs of the %d types, %d differ", jobs, N_LIN_TYPES, differ);
    report(msg, differ == 0);
}

/* ── 2 ── */
static void check_many(void) {
    struct job j = make_job(lin_type("q8_0"), 1, 512, 192);   /* (above the split threshold, a few µs) */
    float *ref = run_job(&j, 1);
    float *o = malloc(sizeof(float) * j.d_out);
    int bad = 0;
    for (int i = 0; i < 100000; i++) {
        if (i % 9973 == 0) nn_threads(2 + i % 5);
        do_job(&j, o);
        if (i % 97 == 0 && memcmp(o, ref, sizeof(float) * j.d_out)) bad++;
    }
    report("100,000 jobs, the thread count changed every 9,973: no hang, every sampled answer the same", bad == 0);
    free(o); free(ref); free_job(&j);
}

/* ── 3 ── */
struct caller { const struct job *j; const float *ref; int bad; };
static void *caller_main(void *arg) {
    struct caller *c = arg;
    float *o = malloc(sizeof(float) * c->j->rows * c->j->d_out);
    for (int i = 0; i < 2000; i++) {
        do_job(c->j, o);
        if (memcmp(o, c->ref, sizeof(float) * c->j->rows * c->j->d_out)) c->bad++;
    }
    free(o);
    return NULL;
}
static void check_two_callers(void) {
    struct job a = make_job(lin_type("iq4_nlx8"), 2, 512, 256), b = make_job(lin_type("f32"), 3, 256, 300);
    float *ra = run_job(&a, 1), *rb = run_job(&b, 1);
    nn_threads(4);
    struct caller ca = { &a, ra, 0 }, cb = { &b, rb, 0 };
    pthread_t ta, tb;
    pthread_create(&ta, NULL, caller_main, &ca);
    pthread_create(&tb, NULL, caller_main, &cb);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    report("two OS threads calling at once, 2,000 jobs each: every answer right", ca.bad == 0 && cb.bad == 0);
    free(ra); free(rb); free_job(&a); free_job(&b);
}

/* ── 4 ── */
static void check_idle(void) {
    nn_threads(4);
    struct job j = make_job(lin_type("q8_0"), 1, 512, 192);
    free(run_job(&j, 4));
    int running, sleeping;
    struct timespec ts = { 0, 300 * 1000000 };   /* past the spin window (2 ms) with room for a loaded machine */
    nanosleep(&ts, NULL);
    nn_threads_state(&running, &sleeping);
    const double c0 = cpu_s();
    struct timespec half = { 0, 500 * 1000000 };
    nanosleep(&half, NULL);
    const double used = cpu_s() - c0;
    char msg[160];
    snprintf(msg, sizeof msg, "idle: %d workers, %d asleep; CPU over 0.5 s of waiting %.4f s", running, sleeping, used);
    report(msg, running == 3 && sleeping == 3 && used < 0.005);
    /* and they wake for the next job (the caller alone would finish it too: only the workers' state tells) */
    struct job big = make_job(lin_type("f32"), 4, 2048, 2048);   /* 16 M multiply-adds: milliseconds */
    float *ref = run_job(&big, 1);
    nn_threads(4);
    free(run_job(&big, 4));
    nanosleep(&ts, NULL);
    nn_threads_state(&running, &sleeping);
    const int before = sleeping;
    /* the job again and again (up to 2 s), the state read between jobs, until all three are seen awake at once: a
     * worker the system has not run yet still counts as asleep, and under a sanitizer one woken late can find the job
     * done and sleep again 2 ms later; back-to-back jobs keep the woken ones spinning while the rest arrive — a pool
     * that never wakes them stays at 3 */
    int fewest = 3, jobs = 0, same = 1;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    do {
        float *o = run_job(&big, 4);
        jobs++;
        same = same && memcmp(o, ref, sizeof(float) * big.rows * big.d_out) == 0;
        free(o);
        nn_threads_state(&running, &sleeping);
        if (sleeping < fewest) fewest = sleeping;
        clock_gettime(CLOCK_MONOTONIC, &t1);
    } while (fewest > 0 && (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec) < 2000000000L);
    snprintf(msg, sizeof msg, "jobs after the sleep wake them (asleep before %d, then %d, %d job%s): the same bytes",
             before, fewest, jobs, jobs == 1 ? "" : "s");
    report(msg, before == 3 && fewest == 0 && same);
    free(ref); free_job(&big); free_job(&j);
}

/* ── 5 ── */
static void check_fork(void) {
    struct job j = make_job(lin_type("q4_0"), 3, 512, 400);
    float *ref = run_job(&j, 1);
    free(run_job(&j, 4));   /* workers running in the parent */
    int running, sleeping;
    nn_threads_state(&running, &sleeping);
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        int r0, s0, r1, s1;
        nn_threads_state(&r0, &s0);
        float *o = run_job(&j, 4);
        nn_threads_state(&r1, &s1);
        _exit(r0 == 0 && r1 == 3 && memcmp(o, ref, sizeof(float) * j.rows * j.d_out) == 0 ? 0 : 1);
    }
    int st = -1;
    waitpid(pid, &st, 0);
    float *o = run_job(&j, 4);
    report("fork: the child starts with none of the parent's 3 workers, starts its own, computes the same bytes",
           running == 3 && WIFEXITED(st) && WEXITSTATUS(st) == 0);
    report("fork: the parent's pool goes on", memcmp(o, ref, sizeof(float) * j.rows * j.d_out) == 0);
    free(o); free(ref); free_job(&j);
}

/* ── 6 ── (no check before this one calls nn_gelu: its first call is the two threads') */
struct gelu_caller { const float *x; float *out; int n; };
static void *gelu_main(void *arg) {
    const struct gelu_caller *g = arg;
    nn_gelu(g->x, g->n, g->out);
    return NULL;
}
static void check_rows(void) {
    enum { R = 37, W = 768, N = R * W };   /* 28,416 values: above the row runs' threshold (16,384) */
    float *x = malloc(sizeof(float) * N), *y = malloc(sizeof(float) * N), *w = malloc(sizeof(float) * W);
    for (int i = 0; i < N; i++) { x[i] = (float)((int)(rnd() % 24001) - 12000) / 1000.0f; y[i] = (float)(rnd() % 1000) / 7.0f; }
    for (int i = 0; i < W; i++) w[i] = small();
    float *g1 = malloc(sizeof(float) * N), *g2 = malloc(sizeof(float) * N), *o = malloc(sizeof(float) * N);
    float *ref[4];
    for (int k = 0; k < 4; k++) ref[k] = malloc(sizeof(float) * N);
    nn_threads(4);
    struct gelu_caller ga = { x, g1, N }, gb = { x, g2, N };
    pthread_t ta, tb;
    pthread_create(&ta, NULL, gelu_main, &ga);
    pthread_create(&tb, NULL, gelu_main, &gb);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    /* the four operations, op k into out (in place where the operation is: out holds x first) */
    #define ROW_OP(k, out) do {                                                                       \
        if ((k) == 0) nn_gelu(x, N, (out));                                                           \
        else if ((k) == 1) { memcpy((out), x, sizeof(float) * N); nn_gelu((out), N, (out)); }         \
        else if ((k) == 2) { memcpy((out), x, sizeof(float) * N); nn_add((out), y, N); }              \
        else nn_rms_norm(x, R, W, 1e-5f, w, (out));                                                   \
    } while (0)
    nn_threads(1);
    for (int k = 0; k < 4; k++) ROW_OP(k, ref[k]);
    report("gelu's first call from two OS threads at once: both the 1-thread answer",
           memcmp(g1, ref[0], sizeof(float) * N) == 0 && memcmp(g2, ref[0], sizeof(float) * N) == 0);
    int differ = 0;
    for (size_t c = 0; c < N_COUNTS; c++) {
        nn_threads(COUNTS[c]);
        for (int k = 0; k < 4; k++) {
            memset(o, 0xff, sizeof(float) * N);   /* a value no run computed shows */
            ROW_OP(k, o);
            if (memcmp(o, ref[k], sizeof(float) * N)) { differ++; printf("     differs: row op %d threads %d\n", k, COUNTS[c]); }
        }
    }
    #undef ROW_OP
    report("row runs: gelu (also in place), add, rms_norm of 37 rows of 768 the same bytes with " COUNTS_TEXT " threads",
           differ == 0);
    for (int k = 0; k < 4; k++) free(ref[k]);
    free(x); free(y); free(w); free(g1); free(g2); free(o);
}

/* ── 7 ── */
static void check_attention(void) {
    enum { NH = 6, GROUP = 3, NKV = NH / GROUP, HD = 64, W = NKV * HD, NPOS = 302, NPAD = 512, NMAX = 40, NA = NMAX * NH * HD,
           NG = 40 * 576 };
    static const int ns[] = { 1, 4, 17, NMAX };   /* (a step, less than a block of NN_ATTN_BLOCK rows, more than one) */
    /* every scratch slot, as nnkern.h sizes it: workers share S, a slot each */
    float *S = malloc(sizeof(float) * NN_ATTN_SLOTS * NN_ATTN_BLOCK * (NPAD + HD));
    float *v = malloc(sizeof(float) * NPOS * W), *Q = malloc(sizeof(float) * NA);
    float *ref = malloc(sizeof(float) * NA), *o = malloc(sizeof(float) * NA);
    void *Kc = malloc(4 * NPAD * W), *Vc = malloc(4 * NPAD * W), *V1 = malloc(4 * NPAD * W);
    for (int i = 0; i < NA; i++) Q[i] = small();
    int differ = 0, runs = 0;
    for (int kind = NN_KV_F32; kind <= NN_KV_Q8_0; kind++) {
        const size_t vb = (size_t)NPAD * W * (kind == NN_KV_F32 ? 4 : 2);
        for (int i = 0; i < NPOS * W; i++) v[i] = small();
        store_k(kind, v, NPOS, W, Kc);
        memset(V1, 0, vb);
        nn_threads(1);
        nn_store_v(kind, v, NPOS, W, V1, 0);
        for (size_t c = 0; c < N_COUNTS; c++) {
            memset(Vc, 0, vb);
            nn_threads(COUNTS[c]);
            nn_store_v(kind, v, NPOS, W, Vc, 0);
            if (memcmp(Vc, V1, vb)) { differ++; printf("     differs: store_v kind %d threads %d\n", kind, COUNTS[c]); }
            runs++;
        }
        for (int mask = 0; mask < 3; mask++)   /* (every position; causal; causal with a window) */
            for (size_t k = 0; k < sizeof ns / sizeof ns[0]; k++) {
                const size_t nb = sizeof(float) * ns[k] * NH * HD;
                struct nn_attn at = { .kv = kind, .causal = mask > 0, .window = mask == 2 ? 45 : 0, .Q = Q, .n = ns[k],
                                      .nh = NH, .group = GROUP, .hd = HD,
                                      .Kc = Kc, .Vc = V1, .npos = NPOS, .npad = NPAD, .scale = 0.125f, .S = S, .A = ref };
                nn_threads(1);
                nn_attention(&at);
                at.A = o;
                for (size_t c = 0; c < N_COUNTS; c++) {
                    memset(o, 0xff, nb);   /* a value no run computed shows */
                    nn_threads(COUNTS[c]);
                    nn_attention(&at);
                    if (memcmp(o, ref, nb)) {
                        differ++;
                        printf("     differs: attention kind %d mask %d rows %d threads %d\n", kind, mask, ns[k], COUNTS[c]);
                    }
                    runs++;
                }
            }
    }
    char msg[160];
    snprintf(msg, sizeof msg, "attention and store_v, each kind of cache: the same bytes with " COUNTS_TEXT " threads (%d runs)", runs);
    report(msg, differ == 0);
    /* swiglu's runs of 16 values and fwht's rows, over 40 rows of 576 */
    float *g = malloc(sizeof(float) * NG), *u = malloc(sizeof(float) * NG), *a = malloc(sizeof(float) * NG), *b = malloc(sizeof(float) * NG);
    for (int i = 0; i < NG; i++) { g[i] = (float)((int)(rnd() % 2001) - 1000) / 100.0f; u[i] = (float)(rnd() % 1000) / 7.0f; }
    differ = 0;
    for (int op = 0; op < 2; op++) {
        for (size_t c = 0; c <= N_COUNTS; c++) {
            float *out = c ? b : a;   /* (the first run: one thread) */
            nn_threads(c ? COUNTS[c - 1] : 1);
            memcpy(out, g, sizeof(float) * NG);
            if (op) nn_fwht(out, 40, 576, 64); else { memset(out, 0xff, sizeof(float) * NG); nn_swiglu(g, u, 40, 576, out); }
            if (c && memcmp(a, b, sizeof(float) * NG)) { differ++; printf("     differs: %s threads %d\n", op ? "fwht" : "swiglu", COUNTS[c - 1]); }
        }
    }
    report("swiglu and fwht over 40 rows of 576: the same bytes with " COUNTS_TEXT " threads", differ == 0);
    free(S); free(v); free(Q); free(ref); free(o); free(Kc); free(Vc); free(V1); free(g); free(u); free(a); free(b);
}

/* ── 8 ── */
static void check_codes(void) {
    enum { R = 21, D_IN = 1536, D_OUT = 336, N = R * D_IN, NO = R * D_OUT };   /* (N: above the row runs' threshold) */
    float *x = malloc(sizeof(float) * N), *T = malloc(sizeof(float) * 256), *m = malloc(sizeof(float) * D_OUT);
    int8_t *g = rbytes(N), *u = rbytes(N), *q = malloc(N), *ref = malloc(N);
    uint8_t *W = rbytes((size_t)D_IN * D_OUT);
    float *o = malloc(sizeof(float) * N), *oref = malloc(sizeof(float) * N);
    int32_t sum[R], sref[R], gsum[R];
    for (int i = 0; i < N; i++) x[i] = i % 5003 ? (float)((int)(rnd() % 24001) - 12000) / 1000.0f : NAN;   /* (counted) */
    for (int i = 0; i < 256; i++) T[i] = (float)((int)(rnd() % 2001) - 1000) / 50.0f;
    for (int j = 0; j < D_OUT; j++) m[j] = (float)(1 + rnd() % 1000) * 1e-6f;
    for (int r = 0; r < R; r++) { gsum[r] = 0; for (int i = 0; i < D_IN; i++) gsum[r] += g[r * D_IN + i]; }
    int differ = 0, bad_ref = 0;
    for (int k = 0; k < 4; k++)   /* (nn_codes, nn_codes_gate, nn_codes_gatef, nn_scale) */
        for (size_t c = 0; c <= N_COUNTS; c++) {
            int8_t *to = c ? q : ref;
            int32_t *s = c ? sum : sref;
            float *f = c ? o : oref;
            memset(to, 0x55, N);
            memset(s, 0x55, sizeof sum);
            memcpy(f, x, sizeof(float) * N);
            nn_threads(c ? COUNTS[c - 1] : 1);
            int bad = 0;
            if (k == 0) bad = nn_codes(x, R, D_IN, 10.0f, to, s);
            else if (k == 1) bad = nn_codes_gate(g, u, T, R, D_IN, to, s);
            else if (k == 2) bad = nn_codes_gatef(g, x, T, R, D_IN, to, s);
            else nn_scale(f, N, 39.19f);
            if (!c) { bad_ref = bad; continue; }
            if (memcmp(q, ref, N) || memcmp(sum, sref, sizeof sum) || memcmp(o, oref, sizeof(float) * N) || bad != bad_ref) {
                differ++;
                printf("     differs: codes op %d threads %d\n", k, COUNTS[c - 1]);
            }
        }
    for (int bits = 2; bits <= 8; bits *= 2)
        for (int rows = 1; rows <= R; rows += 4)
            for (size_t c = 0; c <= N_COUNTS; c++) {
                float *f = c ? o : oref;
                int8_t *to = c ? q : ref;
                memset(f, 0xff, sizeof(float) * NO);
                memset(to, 0x55, NO);
                const struct nn_codes_linear a = { .x = g, .sum = gsum, .W = W, .m = m, .q = to, .out = f, .bits = bits,
                                                   .rows = rows, .d_in = D_IN, .d_out = D_OUT, .round = 1, .f = 0.37f };
                nn_threads(c ? COUNTS[c - 1] : 1);
                nn_codes_linear(&a);
                if (c && (memcmp(q, ref, NO) || memcmp(o, oref, sizeof(float) * NO))) {
                    differ++;
                    printf("     differs: codes_linear %d bits rows %d threads %d\n", bits, rows, COUNTS[c - 1]);
                }
            }
    report("codes.h: codes, gates, scale and the whole-number matmuls the same bytes with " COUNTS_TEXT " threads", differ == 0);
    free(x); free(T); free(m); free(g); free(u); free(q); free(ref); free(W); free(o); free(oref);
}

/* ── 9 ── */
static void check_delta(void) {
    /* (every kernel's work above its threshold for the pool; DELTA: 40 rows, more than one run of them) */
    enum { R = 40, HEADS = 4, KH = 2, SIZE = 128, W = (2 * KH + HEADS) * SIZE, TAPS = 4, NX = R * W, NS = HEADS * SIZE * SIZE,
           NO = R * HEADS * SIZE, GR = 400, NG = GR * HEADS, NMAX = NS };
    float *in = malloc(sizeof(float) * (R + TAPS - 1) * W), *tap = malloc(sizeof(float) * TAPS * W), *cache = malloc(sizeof(float) * R * 64);
    float *g = malloc(sizeof(float) * NG), *b = malloc(sizeof(float) * NG), *S = malloc(sizeof(float) * NS);
    float *out[2], *more[2];   /* (one thread's, and what is compared with it) */
    float dt[HEADS], a[HEADS];
    for (int i = 0; i < (R + TAPS - 1) * W; i++) in[i] = small();
    for (int i = 0; i < TAPS * W; i++) tap[i] = small();
    for (int i = 0; i < NG; i++) { g[i] = small(); b[i] = small(); }
    for (int i = 0; i < NS; i++) S[i] = small();
    for (int h = 0; h < HEADS; h++) { dt[h] = small(); a[h] = -0.05f; }
    for (int t = 0; t < 2; t++) { out[t] = malloc(sizeof(float) * NMAX); more[t] = malloc(sizeof(float) * NMAX); }
    nn_threads(1);
    nn_rope_cache(5, R, 10000.0f, 64, cache);
    static const char *const OPS[] = { "rope, halves", "silu", "gate", "conv", "delta_gates", "delta" };
    int differ = 0;
    for (int op = 0; op < 6; op++)
        for (size_t c = 0; c <= N_COUNTS; c++) {
            float *o = out[c > 0], *m = more[c > 0];
            memset(o, 0xff, sizeof(float) * NMAX);   /* (a value no run computed shows) */
            memset(m, 0xff, sizeof(float) * NMAX);
            nn_threads(c ? COUNTS[c - 1] : 1);
            if (op == 0) { memcpy(o, in, sizeof(float) * NX); nn_rope(o, R, W / SIZE, SIZE, 64, 1, cache); }
            else if (op == 1) nn_silu(in, R, W, o);
            else if (op == 2) { memcpy(o, in, sizeof(float) * NX); nn_gate(o, in + 7, NX); }
            else if (op == 3) nn_conv(in, R, W, tap, TAPS, o);
            else if (op == 4) {
                memcpy(o, g, sizeof(float) * NG); memcpy(m, b, sizeof(float) * NG);
                nn_delta_gates(o, m, GR, HEADS, dt, a);
            } else {
                float *x = malloc(sizeof(float) * NX);
                memcpy(x, in, sizeof(float) * NX); memcpy(m, S, sizeof(float) * NS);
                const struct nn_delta d = { m, x, b, b + R * HEADS, o, R, HEADS, KH, SIZE, 1e-6f };
                nn_delta(&d);
                free(x);
            }
            if (c && (memcmp(out[0], out[1], sizeof(float) * NMAX) || memcmp(more[0], more[1], sizeof(float) * NMAX))) {
                differ++;
                printf("     differs: %s threads %d\n", OPS[op], COUNTS[c - 1]);
            }
        }
    report("delta.h: rope on halves, silu, gate, conv, delta_gates, delta (and its state) the same bytes with " COUNTS_TEXT " threads", differ == 0);
    for (int t = 0; t < 2; t++) { free(out[t]); free(more[t]); }
    free(in); free(tap); free(cache); free(g); free(b); free(S);
}

int main(void) {
    alarm(600); /* a hang fails the run (SIGALRM) instead of stalling it */
    check_same_bits();
    check_many();
    check_two_callers();
    check_idle();
    check_fork();
    check_rows();
    check_attention();
    check_codes();
    check_delta();
    if (!nn_exact(-1)) {
        printf("     the same two on the exact code:\n");
        nn_exact(1);
        check_same_bits();
        check_attention();
        nn_exact(0);
    }
    /* 10: leave with workers running */
    struct job j = make_job(lin_type("q8_0"), 1, 512, 192);
    free(run_job(&j, 4));
    free_job(&j);
    printf("%s\n", failed ? "pool_check: FAILED" : "pool_check: all held (exit with workers alive next)");
    return failed;
}
