/* nnkern.c — the own engine's arithmetic (plan Phases 6.6, 6.7, 7.2, 7.3): one portable C file (GCC 9+ or clang: their
 * vector extensions, which every CPU compiles to its own SIMD; x86 intrinsics only under #if for what the CPU has —
 * F16C's half conversions, ggml's own AVX2 / VNNI integer code, and the lanes on AVX2 — and NEON's for arm64 (NN_NEON):
 * the compilers build poor code from vectors wider than a register (plan 7.7, 7.13); each gives the same numbers as
 * the generic code beside it), no allocation. Lua decides (luamemo/nn/), this computes; every function has a pure-Lua
 * twin in luamemo/nn/kernels_pure.lua with the same arguments, and luamemo/nn/kernels.lua picks one. Bounds are the
 * caller's duty: kernels.lua checks types, counts and block multiples; the buffers' sizes are luamemo/nn/tensor.lua's and the
 * graph's. The only library calls are libm's expf, logf, cosf, sinf, powf and tanhf (llama.cpp calls the same, for the same
 * values; GCC there joins cosf and sinf into sincosf, which glibc answers identically: every float below 2^20
 * compared — build.sh keeps them two calls, as the twin makes them, because macOS's joined __sincosf_stret need not
 * round as cosf and sinf do), whatever memset / memcpy / memmove / fmaf the compiler emits for a loop or a fused multiply-add the
 * CPU lacks, and the thread pool's (plan 7.3: pthreads, clock_gettime, sigfillset, dladdr / dlopen) — the tests check
 * that list. The exported functions are declared in nnkern.h. With nn_threads(n) the matmuls, swiglu, attention and,
 * when large enough, the operations on independent rows (rows_par) share their work among n threads; every output is
 * computed by one thread with the same code, so any n gives the same bits ("the thread pool", below).
 *
 * What it computes is what llama.cpp computes on the same file (owner's decision D17, 2026-12-11), bit for bit where
 * llama.cpp runs ggml's x86-64 build for an AVX-512 CPU (GCC -O3 -march=native, its default build there; plan 6.7
 * measured every stage of SmolLM2's graph equal). A matmul first converts its input rows to the weight type's
 * "vec_dot_type", exactly as ggml does on x86, then takes integer dot products with per-block float scales —
 *     weights F32         input F32          nn_linear_f32
 *     weights F16         input F16          nn_quant_f16   + nn_linear_f16
 *     weights BF16        input BF16         nn_quant_bf16  + nn_linear_bf16
 *     weights Q8_0, Q5_0  input Q8_0         nn_quant_q8_0  + nn_linear_q8_0, nn_linear_q5_0
 *     weights IQ4_NL      input Q8_0         nn_quant_q8_0  + nn_linear_iq4_nl (nn_linear_iq4_nlx8)
 *     weights Q4_0        input Q8_0         nn_quant_q8_0  + nn_linear_q4_0 (nn_linear_q4_0x8)
 *     weights Q2_K … Q6_K  input Q8_K  nn_quant_q8_k + nn_linear_q2_k (nn_linear_q2_kx8), nn_linear_q3_k,
 *                                      nn_linear_q4_k (nn_linear_q4_kx8), nn_linear_q5_k, nn_linear_q6_k
 *     weights IQ4_XS       input Q8_K  nn_quant_q8_k + nn_linear_iq4_xs
 * — and a batch the way llama.cpp computes that many rows: F32 / F16 / BF16 through llamafile's tinyBLAS
 * (nn_linear_*x16; a batch of F16 / BF16 takes its input F16- / BF16-rounded values as floats, nn_quant_f16f /
 * nn_quant_bf16f — the same numbers, widened once a row instead of once a weight tile), a repacked Q2_K / Q4_K four
 * rows at a time (inside nn_linear_q2_kx8 / nn_linear_q4_kx8; a repacked IQ4_NL's or Q4_0's gemm gives each output
 * what its gemv does, nn_linear_iq4_nlx8 / _q4_0x8), Q8_0 / Q5_0 / Q4_0 / IQ4_NL (not repacked) through tinyBLAS
 * (Q8_0's, Q5_0's and Q4_0's the same bits as one row, IQ4_NL's not: its one row is its vec_dot; inside
 * nn_linear_q8_0 / _q5_0 / _q4_0 / _iq4_nl), eight rows or more of Q2_K … Q6_K and IQ4_XS through ggml's tiled matmul
 * (nn_linear_q2_kt … nn_linear_q6_kt, nn_linear_iq4_xst); luamemo/nn/kernels.lua's batch_type picks.
 * The conversions give ggml's bytes exactly (checked against ggml's own from_float, eval/nn/kern_check.c): F16 and
 * BF16 round to nearest even; Q8_0 is x86's quantize_row_q8_0 (scale amax/127 stored as fp16, multiplier 127/amax,
 * round to nearest even); Q8_K is quantize_row_q8_K_ref (multiplier -127/max of the signed largest, nearest int,
 * at most 127, float scale 1/multiplier, sums of 16). The dots' integers are ggml's and so is the order of their
 * float additions: the lanes of its SIMD code, written out below ("the float order of ggml's x86 build"). The
 * dequantisations give ggml's floats bit for bit. On another CPU (ARM, AVX2 only) llama.cpp sums in other lanes and
 * differs from this by rounding; this file gives the same answer on every machine — but where NN_FAST (an arm64 build
 * with dotprod and fp16; plan 7.14, the owner's decision of 2026-12-26): there the types over Q8_0 input and a batch's
 * attention are summed as that CPU does it best (fast_linear.h, fast_attn.h), which differs from x86 by rounding, as
 * llama.cpp's ARM build does. nn_exact(1) gives the answer of every other machine there too.
 * Not llama.cpp's: codes.h, the whole-number arithmetic of a model trained for it (plan 8.7: Gemma 4 E2B "mobile"),
 * which has the same bits on every machine by itself.
 * Every float written is a number or the NaN 0x7fc00000 (canon: LuaJIT misreads other NaNs). nn_f16_to_f32 and the
 * other scalar conversions are exported for eval/nn/kern_check.c, not for Lua: they keep a NaN's payload.
 * An input block that holds an infinity or a NaN gives a NaN scale (and zeros), never a C float-to-int conversion of
 * it (undefined behaviour); its dots are NaN. A finite block past 65504 * 127 overflows the fp16 scale to infinity,
 * byte for byte as ggml does, and its dots are not finite either (llama.cpp's too).
 *
 * Layouts (ggml's, little-endian, as in the file):
 *     Q8_0  34 bytes / 32:  fp16 d; int8 q[32]                                 x = d * q
 *     Q5_0  22 bytes / 32:  fp16 d; uint8 qh[4]; uint8 qs[16]                  x = d * (q5 - 16)
 *     IQ4_NL 18 bytes / 32: fp16 d; uint8 qs[16]                               x = d * kvalues[q4] (value i < 16
 *                           qs[i]'s low nibble, value 16 + i its high nibble; kvalues as IQ4_XS's, below)
 *     Q4_0  18 bytes / 32:  fp16 d; uint8 qs[16]                               x = d * (q4 - 8) (the nibbles as
 *                           IQ4_NL's)
 *     Q2_K  84 bytes / 256: uint8 scales[16]; uint8 qs[64]; fp16 d, dmin
 *                           x = d*sc*q2 - dmin*m (16 groups of 16; scale the low nibble, min the high; value e is
 *                           qs[32·(e/128) + e%32]'s bits 2·((e%128)/32))
 *     Q3_K 110 bytes / 256: uint8 hmask[32]; uint8 qs[64]; uint8 scales[12]; fp16 d
 *                           x = d*(sc - 32)*(q2 - (hbit ? 0 : 4)) (16 groups of 16, 6-bit scales packed as Q4_K's
 *                           12 bytes are; value e's 2 bits are qs[32·(e/128) + e%32]'s bits 2·((e%128)/32), its
 *                           high bit hmask[e%32]'s bit e/32)
 *     Q4_K 144 bytes / 256: fp16 d, dmin; uint8 scales[12]; uint8 qs[128]      x = d*sc*q4 - dmin*m (8 groups of 32)
 *     Q5_K 176 bytes / 256: fp16 d, dmin; uint8 scales[12]; uint8 qh[32]; uint8 qs[128]
 *                           x = d*sc*q5 - dmin*m (as Q4_K; value 64k + i's 5th bit is qh[i % 32]'s bit 2k + i / 32)
 *     Q6_K 210 bytes / 256: uint8 ql[128], qh[64]; int8 scales[16]; fp16 d     x = d*sc*(q6 - 32) (16 groups of 16)
 *     IQ4_XS 136 bytes / 256: fp16 d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128]
 *                           x = d*(ls - 32)*kvalues[q4] (8 groups of 32; ls of group g: scales_l[g/2]'s nibble g%2,
 *                           high 2 bits scales_h's bits 2g; value i < 16 of a group qs[16g + i]'s low nibble, value
 *                           16 + i its high nibble; kvalues ggml's 16 non-linear levels −127 … 113)
 *     Q8_K 292 bytes / 256: float d; int8 q[256]; int16 bsums[16]              (input only)
 *
 * Build: nnkern/build.sh. It MUST be compiled with -ffp-contract=off: the fused multiply-adds ggml's code has are
 * written out (FMA), and any other one the compiler made would round once where ggml rounds twice.
 */
#define _GNU_SOURCE   /* dladdr */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <time.h>

#include "nnkern.h"   /* the exported functions and NN_ABI: every definition below is checked against it */
#include "isa.h"      /* nn_isa_detect, NN_BASELINE */

#define QK8_0 32
#define QK_K 256
#define Q8_0_BYTES 34
#define Q5_0_BYTES 22
#define Q2_K_BYTES 84
#define Q3_K_BYTES 110
#define Q4_K_BYTES 144
#define Q5_K_BYTES 176
#define Q6_K_BYTES 210
#define IQ4_XS_BYTES 136
#define IQ4_NL_BYTES 18
#define Q4_0_BYTES 18
#define Q8_K_BYTES 292

/* The library's ABI version: luamemo refuses a library whose number differs (a stale build is named, not crashed on).
 * Then what it was compiled for against what this CPU offers (nnkern.h's NN_ISA_*): a library built on another machine
 * is refused, not run into SIGILL. These three are called before that answer is known: compiled for the baseline. */
NN_BASELINE int nn_abi(void) { return NN_ABI; }
NN_BASELINE unsigned nn_isa_built(void) {
    unsigned b = 0;
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || defined(__POPCNT__)
    b |= NN_ISA_V2;
#endif
#if defined(__AVX__) || defined(__AVX2__) || defined(__BMI__) || defined(__BMI2__) || defined(__F16C__) \
    || defined(__FMA__) || defined(__LZCNT__) || defined(__MOVBE__)
    b |= NN_ISA_V3;
#endif
#if defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512CD__) || defined(__AVX512DQ__) \
    || defined(__AVX512VL__)
    b |= NN_ISA_V4;
#endif
#ifdef __AVX512VNNI__
    b |= NN_ISA_VNNI512;
#endif
#ifdef __AVXVNNI__
    b |= NN_ISA_AVXVNNI;
#endif
#ifdef __ARM_FEATURE_DOTPROD
    b |= NN_ISA_DOTPROD;
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    b |= NN_ISA_FP16;
#endif
#ifdef __ARM_FEATURE_MATMUL_INT8
    b |= NN_ISA_I8MM;
#endif
    return b;
}
NN_BASELINE unsigned nn_isa_cpu(void) { return nn_isa_detect(); }

/* ── the thread pool (plan 7.3) ─────────────────────────────────────────────────────────────────────────────────
 * A matmul's outputs are independent: out[r][j] is one dot of input row r and weight row j, computed by one thread
 * with the same code whatever the split, so the answer is the same bits for any number of threads. pool_run hands
 * a job's chunks (ranges of weight rows) to whoever claims them first: the calling thread and nn_threads(n) − 1
 * workers, started on the first job that needs them.
 * Waiting: a worker spins (pause) for NN_SPIN_NS after its last job, then sleeps on a condition variable — handing a
 * job to a spinning thread costs ~0.3 µs here (WSL2, i5-11400F), waking a sleeping one 35–110 µs, and a step of the
 * Llama graph is ~200 matmuls a few µs apart; idle, the pool takes no CPU. The caller never sleeps: it claims chunks
 * itself, then spins until the last one is finished.
 * Claims: one 64-bit word, generation << 32 | chunks << 16 | next chunk; a claim is a compare-and-swap that holds only
 * for the job of that generation, and the job's function and context are read after it (a claimed chunk means the job
 * is not finished, so the caller has not moved on to the next one). One caller at a time: a call while the pool is
 * busy (another OS thread) runs on its own thread, serially. A forked child starts with no workers (pthread_atfork);
 * the workers are stopped and joined when the library is unloaded or the process exits (destructor). */
#define NN_MAX_THREADS 64
_Static_assert(NN_ATTN_SLOTS >= NN_MAX_THREADS, "nn_attention's scratch needs a slot for every pool thread");
#ifndef NN_SPIN_NS
#define NN_SPIN_NS 2000000
#endif
/* a job's chunk: fn(ctx, chunk, self), self the thread running it — 0 the caller (also a call run serially), worker
 * i i + 1 — so that a job can give each thread its own slot of a scratch buffer (nn_attention's NN_ATTN_SLOTS) */
typedef void (*pool_fn)(const void *ctx, int chunk, int self);
static struct {
    pthread_mutex_t m;
    pthread_cond_t cv;
    pthread_t tid[NN_MAX_THREADS];
    int want, started, atfork;         /* threads asked for (the caller included); workers running; atfork registered */
    uint32_t gen_next;                 /* the caller's generation counter */
    pool_fn fn;
    const void *ctx;
    atomic_flag busy;
    /* (each on a cache line of its own: the idle workers read gen in a loop, and a claim or a finished chunk written
     * on that line would take it from every one of them) */
    _Alignas(64) _Atomic uint32_t gen;
    _Atomic int sleepers, quit;
    _Alignas(64) _Atomic uint64_t claim;
    _Alignas(64) _Atomic int finished;
    char pad[60];
} pool = { .m = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER, .want = 1, .busy = ATOMIC_FLAG_INIT };

struct pool_arg { uint32_t seen; int self; };   /* a worker's start: the generation it has seen, its self */
static struct pool_arg pool_args[NN_MAX_THREADS];

static inline void relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#endif
}
static int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/* run the chunks of generation g that nobody has claimed yet, as thread self */
static void pool_chunks(uint32_t g, int self) {
    uint64_t w = atomic_load_explicit(&pool.claim, memory_order_acquire);
    for (;;) {
        if ((uint32_t)(w >> 32) != g || (w & 0xffff) >= ((w >> 16) & 0xffff)) return;
        if (atomic_compare_exchange_weak_explicit(&pool.claim, &w, w + 1, memory_order_acq_rel, memory_order_acquire)) {
            pool.fn(pool.ctx, (int)(w & 0xffff), self);
            atomic_fetch_add_explicit(&pool.finished, 1, memory_order_release);
            w = atomic_load_explicit(&pool.claim, memory_order_acquire);
        }
    }
}

static void *pool_worker(void *arg) {
    uint32_t seen = ((const struct pool_arg *)arg)->seen;
    const int self = ((const struct pool_arg *)arg)->self;
    for (;;) {
        uint32_t g;
        int64_t deadline = now_ns() + NN_SPIN_NS;
        int k = 0;
        while ((g = atomic_load_explicit(&pool.gen, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&pool.quit, memory_order_acquire)) return NULL;
            relax();
            if (++k % 64 == 0 && now_ns() > deadline) {
                /* (sleepers before the second look at gen, the caller's gen before its look at sleepers — both
                 * sequentially consistent: either it sees a sleeper and broadcasts, or this sees its generation) */
                pthread_mutex_lock(&pool.m);
                atomic_fetch_add(&pool.sleepers, 1);
                while (atomic_load(&pool.gen) == seen && !atomic_load(&pool.quit)) pthread_cond_wait(&pool.cv, &pool.m);
                atomic_fetch_sub(&pool.sleepers, 1);
                pthread_mutex_unlock(&pool.m);
                deadline = now_ns() + NN_SPIN_NS;
            }
        }
        if (atomic_load_explicit(&pool.quit, memory_order_acquire)) return NULL;
        seen = g;
        pool_chunks(g, self);
    }
}

/* stop and join the workers (holding busy, or with nothing running: at unload). For the baseline: the destructor runs
 * it in a library that was loaded and then refused for its instruction sets. */
NN_BASELINE static void pool_stop(void) {
    if (pool.started == 0) return;
    atomic_store(&pool.quit, 1);
    pthread_mutex_lock(&pool.m);
    pthread_cond_broadcast(&pool.cv);
    pthread_mutex_unlock(&pool.m);
    for (int i = 0; i < pool.started; i++) pthread_join(pool.tid[i], NULL);
    pool.started = 0;
    atomic_store(&pool.quit, 0);
}
__attribute__((destructor)) NN_BASELINE static void pool_unload(void) { pool_stop(); }

/* a forked child has the caller's thread only: no workers, nothing held */
static void pool_atfork_child(void) {
    pool.started = 0;
    pthread_mutex_init(&pool.m, NULL);
    pthread_cond_init(&pool.cv, NULL);
    atomic_store(&pool.sleepers, 0);
    atomic_store(&pool.quit, 0);
    atomic_flag_clear(&pool.busy);
}

/* start the missing workers (holding busy); a thread the system refuses leaves the pool smaller, never broken. The
 * workers block every signal: a signal for the process is the caller's thread's. Before the first, the library pins
 * itself (RTLD_NODELETE): running threads and the atfork handler point into it, and macOS keeps an unloaded
 * library's atfork handlers; the destructor still stops the workers at exit. (-DNN_STATIC: compiled into a program,
 * eval/nn/kern_check.c's and pool_check.c's, which is never unloaded.) */
static void pool_start(void) {
    if (!pool.atfork) {
#ifndef NN_STATIC
        Dl_info me;
        if (!dladdr((void *)pool_start, &me) || !me.dli_fname || !dlopen(me.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE))
            return;
#endif
        pool.atfork = pthread_atfork(NULL, NULL, pool_atfork_child) == 0;
        if (!pool.atfork) return;
    }
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 1 << 20);
    const uint32_t seen = atomic_load(&pool.gen);
    while (pool.started < pool.want - 1) {
        pool_args[pool.started].seen = seen;
        pool_args[pool.started].self = pool.started + 1;
        if (pthread_create(&pool.tid[pool.started], &at, pool_worker, &pool_args[pool.started]) != 0) break;
        pool.started++;
    }
    pthread_attr_destroy(&at);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
}

/* fn(ctx, c, self) for every chunk c of nchunks (at most 65535), on the pool's threads; returns when all are done */
static void pool_run(pool_fn fn, const void *ctx, int nchunks) {
    if (nchunks > 1 && pool.want > 1 && !atomic_flag_test_and_set_explicit(&pool.busy, memory_order_acquire)) {
        if (pool.started < pool.want - 1) pool_start();
        if (pool.started > 0) {
            pool.fn = fn;
            pool.ctx = ctx;
            atomic_store_explicit(&pool.finished, 0, memory_order_relaxed);
            const uint32_t g = ++pool.gen_next;
            atomic_store_explicit(&pool.claim, (uint64_t)g << 32 | (uint64_t)nchunks << 16, memory_order_release);
            atomic_store(&pool.gen, g);
            if (atomic_load(&pool.sleepers) > 0) {
                pthread_mutex_lock(&pool.m);
                pthread_cond_broadcast(&pool.cv);
                pthread_mutex_unlock(&pool.m);
            }
            pool_chunks(g, 0);
            while (atomic_load_explicit(&pool.finished, memory_order_acquire) < nchunks) relax();
            atomic_flag_clear_explicit(&pool.busy, memory_order_release);
            return;
        }
        atomic_flag_clear_explicit(&pool.busy, memory_order_release);
    }
    for (int c = 0; c < nchunks; c++) fn(ctx, c, 0);
}

/* n ≥ 1: compute with n threads (the caller and n − 1 workers, started when a job needs them; with more than that
 * running, all are stopped, and the next job starts the new number); n ≤ 0: ask. Returns the count in force. (Waits
 * for a job running on another thread to finish.) */
int nn_threads(int n) {
    if (n <= 0) return pool.want;
    if (n > NN_MAX_THREADS) n = NN_MAX_THREADS;
    while (atomic_flag_test_and_set_explicit(&pool.busy, memory_order_acquire)) relax();
    if (pool.started > n - 1) pool_stop();
    pool.want = n;
    atomic_flag_clear_explicit(&pool.busy, memory_order_release);
    return n;
}

/* for the tests: the workers running and how many of them sleep */
void nn_threads_state(int *running, int *sleeping) {
    *running = pool.started;
    *sleeping = atomic_load(&pool.sleepers);
}

/* Independent rows on the pool (plan 7.4): an operation that computes each row on its own (a norm, a conversion, the
 * residual add) runs its rows in runs, one a thread, when there are two or more and rows · width reaches
 * ROWS_MIN_WORK values; else all of them on the caller — so a step's one row stays on one thread, where ggml keeps it.
 * fn(ctx, r0, r1) computes rows r0 … r1 − 1 as it computes them all: the same bits at any thread count.
 * rows_par_min: with another threshold than ROWS_MIN_WORK (nn_swiglu's, whose value costs an exp). */
#ifndef ROWS_MIN_WORK
#define ROWS_MIN_WORK 16384
#endif
typedef void (*rows_fn)(const void *ctx, int r0, int r1);
struct rows_job { rows_fn fn; const void *ctx; int rows, nchunks; };
static void rows_chunk(const void *ctx, int c, int self) {
    (void)self;
    const struct rows_job *j = (const struct rows_job *)ctx;
    j->fn(j->ctx, (int)((int64_t)j->rows * c / j->nchunks), (int)((int64_t)j->rows * (c + 1) / j->nchunks));
}
static void rows_par_min(rows_fn fn, const void *ctx, int rows, int width, int min_work) {
    const int nchunks = pool.want < rows ? pool.want : rows;
    if (rows <= 0) return;
    if (nchunks <= 1 || (double)rows * width < min_work) { fn(ctx, 0, rows); return; }
    const struct rows_job j = { fn, ctx, rows, nchunks };
    pool_run(rows_chunk, &j, nchunks);
}
static void rows_par(rows_fn fn, const void *ctx, int rows, int width) {
    rows_par_min(fn, ctx, rows, width, ROWS_MIN_WORK);
}

/* ── bits ─────────────────────────────────────────────────────────────────────────────────────────────────────── */
static inline uint32_t f2u(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
/* a little-endian uint16 (a load the compiler vectorizes; on a big-endian host, its bytes swapped) */
static inline uint16_t rd16(const uint8_t *p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap16(v);
#endif
    return v;
}
static inline void wr16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

/* Every float this library writes is a number or the NaN 0x7fc00000. LuaJIT reads a NaN with other payload bits (one
 * a hostile file can hold, and arithmetic carries along) as a value of a wrong type — nil, a string, a table — so
 * none may reach Lua. */
static inline float canon(float v) { return v != v ? u2f(0x7fc00000u) : v; }

/* fp32 → fp16, round to nearest even (what F16C's vcvtps2ph gives); a NaN becomes the quiet NaN 0x7e00 with its sign.
 * (The exported conversions are thin wrappers over static ones: built -fPIC, an exported function may be replaced at
 * load time, so the compiler won't inline it into the kernels that call it.) */
static inline uint16_t f32_to_f16(float f) {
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
uint16_t nn_f32_to_f16(float f) { return f32_to_f16(f); }

/* fp16 → fp32, exact (a NaN keeps its payload). Without branches, so a loop of them vectorizes (plan 7.2): the
 * exponent and mantissa shifted into place and rebiased (by 112, or to all ones for an infinity or NaN); a subnormal
 * half (exponent 0) is 2^-14 · (1 + m/1024) − 2^-14 = m · 2^-24, a subtraction of floats that is exact; then the sign. */
static inline float f16_to_f32(uint16_t h) {
    const uint32_t em = (uint32_t)h & 0x7fffu, e = em & 0x7c00u;
    const uint32_t o = (em << 13) + (e == 0x7c00u ? 224u << 23 : 112u << 23);
    const float sub = u2f(o + (1u << 23)) - u2f(113u << 23);
    return u2f(f2u(e == 0 ? sub : u2f(o)) | ((uint32_t)(h & 0x8000u) << 16));
}
float nn_f16_to_f32(uint16_t h) { return f16_to_f32(h); }

/* A block's fp16 scale → fp32 (plan 7.2b): F16C's vcvtph2ps where the CPU has it — one instruction for the dozen of
 * f16_to_f32, which the compiler turns into branches when it does not vectorize it. The same number; a NaN comes out
 * quiet, and only arithmetic (a NaN either way) and canon see it. */
#if defined(__F16C__) || defined(__AVX2__)
#include <immintrin.h>
#endif
/* arm64 (plan 7.7): NEON is the baseline there, and with it the half ↔ float conversions (fcvt / fcvtl / fcvtn); each
 * NN_NEON path gives the numbers the generic code beside it gives (eval/nn/arch_check.sh: the arm64 build's bits
 * against x86's, under qemu). Little-endian only: the vector loads read the file's byte order as the lanes'. */
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define NN_NEON 1
#include <arm_neon.h>
/* canon on 4 lanes */
static inline float32x4_t canon4(float32x4_t v) {
    return vbslq_f32(vceqq_f32(v, v), v, vreinterpretq_f32_u32(vdupq_n_u32(0x7fc00000u)));
}
#endif
/* Exact or fast (nnkern.h's nn_exact; plan 7.14): NN_FAST where the build has fast_linear.h's and fast_attn.h's
 * instructions. The choice is read once a call, on the calling thread: a job is all one or the other. */
#if defined(NN_NEON) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define NN_FAST 1
#else
#define NN_FAST 0
#endif
static int exact_only = !NN_FAST;
int nn_exact(int n) {
    if (NN_FAST && n >= 0) exact_only = n != 0;
    return exact_only;
}
static inline float f16s(const uint8_t *p) {
#if defined(__F16C__)
    return _cvtsh_ss(rd16(p));
#elif defined(NN_NEON)
    __fp16 h;   /* (fcvt: exact; a signalling NaN comes out quiet, as from vcvtph2ps) */
    __builtin_memcpy(&h, p, 2);
    return (float)h;
#else
    return f16_to_f32(rd16(p));
#endif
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

/* ── input conversions: rows of n floats (the row's stride is n) → rows in the vec_dot type ───────────────────────
 * quant_TYPE(x, rows, n, out) converts on the calling thread; the exported nn_quant_TYPE spreads the rows over the
 * pool (rows_par: each row, each block, on its own). */
/* (F16C, plan 7.2b: vcvtps2ph 8 at a time — round to nearest even, as f32_to_f16 — and its NaNs, which keep part of
 * the payload, made f32_to_f16's: the quiet NaN 0x7e00 with the sign) */
static void quant_f16(const float *x, int rows, int n, void *outv) {
    uint16_t *out = (uint16_t *)outv;
    size_t i = 0;
    const size_t t = (size_t)rows * n;
#if defined(__F16C__)
    for (; i + 8 <= t; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i nan32 = _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        const __m128i nan = _mm_packs_epi32(_mm256_castsi256_si128(nan32), _mm256_extractf128_si256(nan32, 1));
        const __m128i q = _mm_or_si128(_mm_and_si128(h, _mm_set1_epi16((short)0x8000)), _mm_set1_epi16(0x7e00));
        _mm_storeu_si128((__m128i *)(void *)(out + i), _mm_blendv_epi8(h, q, nan));
    }
#elif defined(NN_NEON)
    /* (fcvtn, 4 at a time: round to nearest even under the default FPCR; a NaN made f32_to_f16's, as above) */
    for (; i + 4 <= t; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        const uint16x4_t h = vreinterpret_u16_f16(vcvt_f16_f32(v));
        const uint16x4_t nan = vmovn_u32(vmvnq_u32(vceqq_f32(v, v)));
        const uint16x4_t q = vorr_u16(vand_u16(h, vdup_n_u16(0x8000)), vdup_n_u16(0x7e00));
        vst1_u16(out + i, vbsl_u16(nan, q, h));
    }
#endif
    for (; i < t; i++) out[i] = f32_to_f16(x[i]);
}

static void quant_bf16(const float *x, int rows, int n, void *outv) {
    uint16_t *out = (uint16_t *)outv;
    for (size_t i = 0, t = (size_t)rows * n; i < t; i++) out[i] = nn_f32_to_bf16(x[i]);
}

/* F16 / BF16 values held as floats, the input of a batch of F16 / BF16 weights (nn_linear_f16x16, bf16x16): each
 * value f16_to_f32(f32_to_f16(x)) / bf16_to_f32(nn_f32_to_bf16(x)) — exact widenings of the halves ggml's batch reads —
 * and a NaN canon's. (F16C: vcvtps2ph and back, 8 at a time. BF16 without branches, which the compiler vectorizes:
 * GGML_FP32_TO_BF16's rounding, u + 0x7fff + bit 16, its low half cleared; a NaN, |u| above the infinity, 0x7fc00000.) */
static void quant_f16f(const float *x, int rows, int n, void *outv) {
    float *out = (float *)outv;
    size_t i = 0;
    const size_t t = (size_t)rows * n;
#if defined(__F16C__)
    for (; i + 8 <= t; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 w = _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        _mm256_storeu_ps(out + i, _mm256_blendv_ps(w, _mm256_set1_ps(u2f(0x7fc00000u)), _mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
    }
#elif defined(NN_NEON)
    for (; i + 4 <= t; i += 4) vst1q_f32(out + i, canon4(vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(x + i)))));
#endif
    for (; i < t; i++) out[i] = canon(f16_to_f32(f32_to_f16(x[i])));
}
static void quant_bf16f(const float *x, int rows, int n, void *outv) {
    float *out = (float *)outv;
    for (size_t i = 0, t = (size_t)rows * n; i < t; i++) {
        const uint32_t u = f2u(x[i]), r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        out[i] = u2f((u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : r);
    }
}

/* n a multiple of 32; out holds rows * n/32 blocks of 34 bytes. */
/* (AVX2, plan 7.3: the block's largest magnitude by vmaxps — a maximum of finite values, which no order changes —
 * and the 32 products rounded by nearest_int's own addition, packed to bytes in order; the same bytes) */
static void quant_q8_0(const float *x, int rows, int n, void *outv) {
    uint8_t *out = (uint8_t *)outv;
    size_t nb = (size_t)rows * (n / QK8_0);
    for (size_t b = 0; b < nb; b++, x += QK8_0, out += Q8_0_BYTES) {
        int8_t *q = (int8_t *)(out + 2);
#if defined(__AVX2__)
        const __m256 sign = _mm256_set1_ps(-0.0f), inf = _mm256_set1_ps(INFINITY);
        __m256 v[4], m = _mm256_setzero_ps(), bad = _mm256_setzero_ps();
        for (int k = 0; k < 4; k++) {
            v[k] = _mm256_loadu_ps(x + 8 * k);
            const __m256 a = _mm256_andnot_ps(sign, v[k]);
            bad = _mm256_or_ps(bad, _mm256_cmp_ps(a, inf, _CMP_NLT_UQ));   /* an infinity or a NaN */
            m = _mm256_max_ps(m, a);
        }
        const int ok = _mm256_movemask_ps(bad) == 0;
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
#else
        uint32_t um = 0;   /* (the largest |x| by its bits, as in quant_q8_k) */
        for (int j = 0; j < QK8_0; j++) {
            const uint32_t a = f2u(x[j]) & 0x7fffffffu;
            um = a > um ? a : um;
        }
        const int ok = um < 0x7f800000u;
        const float amax = u2f(um);
#endif
        if (!ok) {
            wr16(out, 0x7e00u);
            for (int j = 0; j < QK8_0; j++) q[j] = 0;
            continue;
        }
        const float d = amax / 127.f;
        wr16(out, f32_to_f16(d));
        const float id = amax != 0.0f ? 127.f / amax : 0.0f;
#if defined(__AVX2__)
        /* nearest_int: (bits of v + 12582912) & 0x7fffff − 0x400000 */
        __m256i i32[4];
        for (int k = 0; k < 4; k++) {
            const __m256 t = _mm256_add_ps(_mm256_mul_ps(v[k], _mm256_set1_ps(id)), _mm256_set1_ps(12582912.f));
            i32[k] = _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), _mm256_set1_epi32(0x007fffff)),
                                      _mm256_set1_epi32(0x00400000));
        }
        /* (−127 … 127: the packs saturate nothing; they interleave 128-bit halves, which the permute undoes) */
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i32[0], i32[1]), _mm256_packs_epi32(i32[2], i32[3]));
        _mm256_storeu_si256((__m256i *)(void *)q, _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
#else
        for (int j = 0; j < QK8_0; j++) {
            float v = x[j] * id;
            q[j] = (int8_t)nearest_int(v);
        }
#endif
    }
}

/* n a multiple of 256; out holds rows * n/256 blocks of 292 bytes. */
static void quant_q8_k(const float *x, int rows, int n, void *outv) {
    uint8_t *out = (uint8_t *)outv;
    size_t nb = (size_t)rows * (n / QK_K);
    for (size_t b = 0; b < nb; b++, x += QK_K, out += Q8_K_BYTES) {
        /* (ggml's amax and max — the first value of that size: its loop takes a larger one only — found as the
         * largest |x| by its bits, an unsigned maximum the compiler vectorises, and then the first value of that
         * size; a NaN's bits are above every finite value's and ∞'s) */
        uint32_t um = 0;
        for (int j = 0; j < QK_K; j++) {
            const uint32_t a = f2u(x[j]) & 0x7fffffffu;
            um = a > um ? a : um;
        }
        const int ok = um < 0x7f800000u;
        int8_t *q = (int8_t *)(out + 4);
        uint8_t *bs = out + 4 + QK_K;
        float d;
        if (!ok || um == 0) {
            d = ok ? 0.0f : u2f(0x7fc00000u);
            for (int j = 0; j < QK_K; j++) q[j] = 0;
            for (int j = 0; j < QK_K / 16; j++) wr16(bs + 2 * j, 0);
        } else {
            int f = 0;
            while ((f2u(x[f]) & 0x7fffffffu) != um) f++;
            const float max = x[f];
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

/* the exported conversions: rows over the pool, ROW_BYTES the bytes of an output row (n values) */
struct conv { void (*fn)(const float *, int, int, void *); const float *x; int n; size_t rb; uint8_t *out; };
static void conv_rows(const void *ctx, int r0, int r1) {
    const struct conv *a = (const struct conv *)ctx;
    a->fn(a->x + (size_t)r0 * a->n, r1 - r0, a->n, a->out + (size_t)r0 * a->rb);
}
#define CONV(NAME, OUT_T, ROW_BYTES)                                                                                \
    void nn_quant_##NAME(const float *x, int rows, int n, OUT_T *out) {                                             \
        const struct conv a = { quant_##NAME, x, n, (ROW_BYTES), (uint8_t *)out };                                  \
        rows_par(conv_rows, &a, rows, n);                                                                           \
    }
CONV(f16, uint16_t, 2 * (size_t)n)
CONV(bf16, uint16_t, 2 * (size_t)n)
CONV(f16f, float, 4 * (size_t)n)
CONV(bf16f, float, 4 * (size_t)n)
CONV(q8_0, uint8_t, (size_t)(n / QK8_0) * Q8_0_BYTES)
CONV(q8_k, uint8_t, (size_t)(n / QK_K) * Q8_K_BYTES)

/* ── linear: out[r][j] = dot(input row r, weight row j) (+ bias[j]); the input in the weight type's vec_dot type ─
 * Each type's lin_* computes the weight rows j0 … j1 − 1 for every input row; its nn_linear_* hands ranges of them
 * to the pool (linear_par). */
struct lin {
    const void *xq;
    int rows, d_in;
    const void *W;
    int d_out;
    const float *bias;
    float *out;
};
typedef void (*lin_fn)(const struct lin *a, int j0, int j1);
#define LIN_UNPACK                                                                                                  \
    const void *xq = a->xq;                                                                                         \
    const int rows = a->rows, d_in = a->d_in, d_out = a->d_out;                                                     \
    const void *W = a->W;                                                                                           \
    const float *bias = a->bias;                                                                                    \
    float *out = a->out;                                                                                            \
    (void)rows

/* A job is split when it holds at least LIN_MIN_WORK multiply-adds, in up to LIN_CHUNKS chunks a thread of whole
 * groups of gran weight rows (the last group ends at d_out: gran 16 for the outer-product tiles, OP_LANES rows a tile; for
 * q4_kx8, whose d_out kernels.lua keeps a multiple of 8, every chunk is then whole groups of 8 for its gemv) */
#ifndef LIN_MIN_WORK
#define LIN_MIN_WORK 32768
#endif
#ifndef LIN_CHUNKS
#define LIN_CHUNKS 4
#endif
struct lin_job { const struct lin *a; lin_fn fn; int groups, gran, nchunks; };
static void lin_chunk(const void *ctx, int c, int self) {
    (void)self;
    const struct lin_job *jb = (const struct lin_job *)ctx;
    const int g0 = (int)((int64_t)jb->groups * c / jb->nchunks), g1 = (int)((int64_t)jb->groups * (c + 1) / jb->nchunks);
    const int j1 = g1 * jb->gran;
    jb->fn(jb->a, g0 * jb->gran, j1 < jb->a->d_out ? j1 : jb->a->d_out);
}
static void linear_par(lin_fn fn, int gran, const void *xq, int rows, int d_in, const void *W, int d_out,
                       const float *bias, float *out) {
    const struct lin a = { xq, rows, d_in, W, d_out, bias, out };
    const int groups = (d_out + gran - 1) / gran;
    int nchunks = pool.want * LIN_CHUNKS;
    if (nchunks > groups) nchunks = groups;
    if (nchunks > 0xffff) nchunks = 0xffff;
    if (pool.want <= 1 || nchunks <= 1 || (double)rows * d_in * d_out < LIN_MIN_WORK) { fn(&a, 0, d_out); return; }
    const struct lin_job jb = { &a, fn, groups, gran, nchunks };
    pool_run(lin_chunk, &jb, nchunks);
}
#define LINEAR(FN, GRAN) linear_par(FN, GRAN, xq, rows, d_in, W, d_out, bias, out);

/* (Each pool chunk's weight rows fit in L2 — linear_par makes LIN_CHUNKS chunks a thread — so the input rows go
 * row after row: a blocked loop, measured on Q8_0 at 512 rows, was no faster, plan 7.4.) */
#define ROW_LOOP(XBYTES, WBYTES, DOT) ROWS_LOOP(0, rows, XBYTES, WBYTES, DOT)
#define ROWS_LOOP(R0, R1, XBYTES, WBYTES, DOT)                                                                      \
    for (int r = (R0); r < (R1); r++) {                                                                             \
        const uint8_t *xr = (const uint8_t *)xq + (size_t)r * (XBYTES);                                             \
        float *y = out + (size_t)r * d_out;                                                                         \
        for (int j = j0; j < j1; j++) {                                                                             \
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

static inline float h2f(const uint8_t *p, int i) { return f16_to_f32(rd16(p + 2 * i)); }
static inline float b2f(const uint8_t *p, int i) { return bf16_to_f32(rd16(p + 2 * i)); }

/* ── vectors ──────────────────────────────────────────────────────────────────────────────────────────────────────
 * A kernel holds its values in the types below and works on them only through their functions: lanes16 / ilanes16 (16
 * floats / int32), lanes8 / ilanes8 (ggml's 8 lanes), bytes32 / ubytes32 (a block's 32 values). On arm64, and lanes16 /
 * ilanes16 on AVX2, each is a struct of named registers: never write arithmetic on a raw vector wider than the CPU's
 * registers (v16f, v32u8 …) in a hot loop, which GCC takes apart lane by lane there (plan 7.13).
 * The generic code is GCC / clang vector extensions (plan 7.2), which the compiler turns into each CPU's instructions;
 * values move in and out by memcpy, so nothing needs alignment. Only vector_size, element access, bit casts between
 * vectors of one size and __builtin_convertvector are used (GCC 9+, clang). Intrinsics only under #if for what the CPU
 * has (x86: F16C, AVX2, AVX-512, VNNI; arm64: NN_NEON), each giving the numbers the generic code beside it gives:
 * eval/nn/kern_check.sh checks the native, --avx2 and --portable builds against ggml, eval/nn/arch_check.sh every x86
 * and arm64 build against the native one.
 * The comparison rule: a vector comparison's lane mask (all ones where it holds) goes into a variable of its vector
 * type, never straight into a cast. clang on POWER (AltiVec) types that result as vector bool and has announced it
 * will follow IBM XL there (-faltivec-src-compat=xl: a comparison gives one int, "every lane holds"); the typed
 * variable then fails to compile, where a cast would quietly make a vector of the int. Until then its deprecation
 * warning is silenced, so the -Werror build goes through (riscv64, ppc64le, s390x: compiled in CI, not supported). */
#if !defined(__clang__) && (!defined(__GNUC__) || __GNUC__ < 9)
#error "nnkern needs GCC 9 or later, or clang (vector extensions)"
#endif
#if defined(__clang__) && defined(__ALTIVEC__)
#if __has_warning("-Wdeprecated-altivec-src-compat")
#pragma clang diagnostic ignored "-Wdeprecated-altivec-src-compat"
#endif
#endif
typedef int8_t v32i8 __attribute__((vector_size(32)));
typedef int16_t v32i16 __attribute__((vector_size(64)));
typedef int32_t v16i32 __attribute__((vector_size(64)));
typedef uint32_t v16u32 __attribute__((vector_size(64)));
typedef int64_t v8i64 __attribute__((vector_size(64)));
typedef uint64_t v8u64 __attribute__((vector_size(64)));
typedef uint8_t v32u8 __attribute__((vector_size(32)));
typedef uint64_t v4u64 __attribute__((vector_size(32)));
typedef int32_t v8i32 __attribute__((vector_size(32)));
typedef int32_t v4i32 __attribute__((vector_size(16)));
typedef float v8f __attribute__((vector_size(32)));
/* 8 halves → 8 floats (exact): F16C's vcvtph2ps where the CPU has it, else f16_to_f32 lane by lane */
static inline v8f ld8h(const uint8_t *p) {
#if defined(__F16C__)
    return (v8f)_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)p));
#elif defined(NN_NEON)
    const float32x4_t lo = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(p))),
                      hi = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(p + 8)));
    v8f f;
    __builtin_memcpy(&f, &lo, 16);
    __builtin_memcpy((uint8_t *)&f + 16, &hi, 16);
    return f;
#else
    v8f f;
    for (int i = 0; i < 8; i++) f[i] = h2f(p, i);
    return f;
#endif
}
/* 16 lanes (plan 7.3): one register of AVX-512 where the CPU has it — the width ggml's float dots use — else the
 * compiler's two of 8 (four of 4); the same lanes either way, so the same floats, and on AVX-512 half the
 * instructions a row (measured on BF16: 1.05× ggml's time with two vectors of 8 and the lanes reduced through
 * memory, 0.95× with these). */
typedef float v16f __attribute__((vector_size(64)));
typedef float v4f __attribute__((vector_size(16)));
typedef uint16_t v16u16 __attribute__((vector_size(32)));
/* The kernels hold them as lanes16 (16 floats) and ilanes16 (16 int32), and work on them only by the functions here,
 * each one operation on every lane. Where the CPU's registers are narrower and these kernels are meant to be fast —
 * arm64 (four NEON registers), AVX2 without AVX-512 (two) — they are structs of named registers (plan 7.13): GCC keeps
 * a vector wider than the CPU's registers in memory and took such operations apart lane by lane (on arm64 a Q8_0 dot
 * cost it twice clang's instructions, a Q5_0 one four times; on AVX2 the float tiles took up to four times as long).
 * Elsewhere they are the vector itself: one AVX-512 register, or the generic code. LANE_REGS: 16 lanes stay in
 * registers. */
#if defined(NN_NEON) || (defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__))
#define LANE_REGS 1
/* The register (freg, ireg), a formula for each of the struct's (EACH(OP): OP(its name, its first lane)), and what
 * needs an instruction of its own; R_MAX: x where x > y, else y; R_FMA: z + x·y rounded once */
#if defined(NN_NEON)
typedef float32x4_t freg;
typedef int32x4_t ireg;
typedef struct { freg a, b, c, d; } lanes16;
typedef struct { ireg a, b, c, d; } ilanes16;
#define EACH(OP) { OP(a, 0), OP(b, 4), OP(c, 8), OP(d, 12) }
#define R_LD(p) vld1q_f32(p)
#define R_LDI(p) vld1q_s32(p)
#define R_SPLAT(x) vdupq_n_f32(x)
#define R_SPLATI(x) vdupq_n_s32(x)
#define R_SCALE(x, s) vmulq_n_f32(x, s)
#define R_CVT(x) vcvtq_f32_s32(x)
#define R_MAX(x, y) vbslq_f32(vcgtq_f32(x, y), x, y)
#define R_FMA(x, y, z) vfmaq_f32(z, x, y)
#define R_MLAN(x, s, z) vmlaq_n_s32(z, x, s)
static inline void st16f(float *p, lanes16 v) {
    vst1q_f32(p, v.a); vst1q_f32(p + 4, v.b); vst1q_f32(p + 8, v.c); vst1q_f32(p + 12, v.d);
}
#else
typedef __m256 freg;
typedef v8i32 ireg;
typedef struct { freg a, b; } lanes16;
typedef struct { ireg a, b; } ilanes16;
#define EACH(OP) { OP(a, 0), OP(b, 8) }
#define R_LD(p) _mm256_loadu_ps(p)
#define R_LDI(p) (ireg)_mm256_loadu_si256((const __m256i *)(const void *)(p))
#define R_SPLAT(x) _mm256_set1_ps(x)
#define R_SPLATI(x) (ireg)_mm256_set1_epi32(x)
#define R_SCALE(x, s) _mm256_mul_ps(x, _mm256_set1_ps(s))
#define R_CVT(x) _mm256_cvtepi32_ps((__m256i)(x))
#define R_MAX(x, y) _mm256_max_ps(x, y)
#define R_FMA(x, y, z) _mm256_fmadd_ps(x, y, z)
#define R_MLAN(x, s, z) ((z) + (x) * (s))
static inline void st16f(float *p, lanes16 v) { _mm256_storeu_ps(p, v.a); _mm256_storeu_ps(p + 8, v.b); }
static inline ilanes16 add16i(ilanes16 x, ilanes16 y) { return (ilanes16){ x.a + y.a, x.b + y.b }; }   /* (dp4s_add's) */
#endif
#define LD_(r, l) R_LD((const float *)(const void *)p + l)
static inline lanes16 ld16fb(const uint8_t *p) { return (lanes16)EACH(LD_); }
#define LDI_(r, l) R_LDI(p + l)
static inline ilanes16 ld16i(const int32_t *p) { return (ilanes16)EACH(LDI_); }
/* (0 + x: a −0 becomes +0, as in the generic form; no result here depends on it) */
#define SPLAT_(r, l) v
static inline lanes16 splat16(float x) { const freg v = R_SPLAT(0.0f + x); return (lanes16)EACH(SPLAT_); }
static inline ilanes16 splat16i(int32_t x) { const ireg v = R_SPLATI(x); return (ilanes16)EACH(SPLAT_); }
static inline float lane16(const lanes16 *v, int l) {
    float f;
    __builtin_memcpy(&f, (const uint8_t *)v + 4 * l, 4);
    return f;
}
#define ADD_(r, l) x.r + y.r
static inline lanes16 add16(lanes16 x, lanes16 y) { return (lanes16)EACH(ADD_); }
#define SUB_(r, l) x.r - y.r
static inline lanes16 sub16(lanes16 x, lanes16 y) { return (lanes16)EACH(SUB_); }
#define MUL_(r, l) x.r * y.r
static inline lanes16 mul16(lanes16 x, lanes16 y) { return (lanes16)EACH(MUL_); }
#define SCALE_(r, l) R_SCALE(x.r, s)
static inline lanes16 scale16(lanes16 x, float s) { return (lanes16)EACH(SCALE_); }
#define NEG_(r, l) -x.r
static inline lanes16 neg16(lanes16 x) { return (lanes16)EACH(NEG_); }
#define CVT_(r, l) R_CVT(x.r)
static inline lanes16 cvt16(ilanes16 x) { return (lanes16)EACH(CVT_); }
#define MAX_(r, l) R_MAX(x.r, y.r)
static inline lanes16 max16(lanes16 x, lanes16 y) { return (lanes16)EACH(MAX_); }
#define FMA_(r, l) R_FMA(x.r, y.r, z.r)
static inline lanes16 fma16(lanes16 x, lanes16 y, lanes16 z) { return (lanes16)EACH(FMA_); }
#define MLA_(r, l) z.r + x.r * y.r
static inline ilanes16 mla16i(ilanes16 x, ilanes16 y, ilanes16 z) { return (ilanes16)EACH(MLA_); }
#define MLAN_(r, l) R_MLAN(x.r, s, z.r)
static inline ilanes16 mla16in(ilanes16 x, int32_t s, ilanes16 z) { return (ilanes16)EACH(MLAN_); }
#else
#if defined(__AVX512F__)
#define LANE_REGS 1
#else
#define LANE_REGS 0
#endif
typedef v16f lanes16;
typedef v16i32 ilanes16;
static inline lanes16 ld16fb(const uint8_t *p) { lanes16 v; __builtin_memcpy(&v, p, 64); return v; }
static inline void st16f(float *p, lanes16 v) { __builtin_memcpy(p, &v, 64); }
static inline ilanes16 ld16i(const int32_t *p) { ilanes16 v; __builtin_memcpy(&v, p, 64); return v; }
static inline ilanes16 add16i(ilanes16 x, ilanes16 y) { return x + y; }
static inline float lane16(const lanes16 *v, int l) { return (*v)[l]; }
static inline lanes16 splat16(float x) { return (lanes16){ 0 } + x; }
static inline ilanes16 splat16i(int32_t x) { return (ilanes16){ 0 } + x; }
static inline lanes16 add16(lanes16 x, lanes16 y) { return x + y; }
static inline lanes16 sub16(lanes16 x, lanes16 y) { return x - y; }
static inline lanes16 mul16(lanes16 x, lanes16 y) { return x * y; }
static inline lanes16 scale16(lanes16 x, float s) { return x * s; }
static inline lanes16 neg16(lanes16 x) { return -x; }
static inline lanes16 cvt16(ilanes16 x) { return __builtin_convertvector(x, lanes16); }
/* x where x > y, else y (a NaN on either side: y) */
static inline lanes16 max16(lanes16 x, lanes16 y) {
    const ilanes16 gt = x > y;
    return (lanes16)(((ilanes16)x & gt) | ((ilanes16)y & ~gt));
}
/* z + x·y lane by lane, one rounding each (vector fused multiply-adds, or libm's fmaf where the CPU has none) */
static inline lanes16 fma16(lanes16 x, lanes16 y, lanes16 z) {
#if defined(__AVX512F__)
    return (lanes16)_mm512_fmadd_ps((__m512)x, (__m512)y, (__m512)z);
#else
    lanes16 r;
    for (int l = 0; l < 16; l++) r[l] = FMA(x[l], y[l], z[l]);
    return r;
#endif
}
/* z + x·y of integers, y a vector or one number for every lane */
static inline ilanes16 mla16i(ilanes16 x, ilanes16 y, ilanes16 z) { return z + x * y; }
static inline ilanes16 mla16in(ilanes16 x, int32_t s, ilanes16 z) { return z + x * s; }
#endif
static inline lanes16 ld16f(const float *p) { return ld16fb((const uint8_t *)p); }
/* 16 halves → 16 floats (exact) */
static inline lanes16 ld16h(const uint8_t *p) {
#if defined(__AVX512F__)
    return (lanes16)_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(const void *)p));
#elif defined(NN_NEON)
    const float16x8_t lo = vreinterpretq_f16_u8(vld1q_u8(p)), hi = vreinterpretq_f16_u8(vld1q_u8(p + 16));
    return (lanes16){ vcvt_f32_f16(vget_low_f16(lo)), vcvt_high_f32_f16(lo),
                      vcvt_f32_f16(vget_low_f16(hi)), vcvt_high_f32_f16(hi) };
#else
    const v8f lo = ld8h(p), hi = ld8h(p + 16);
    lanes16 v;
    __builtin_memcpy(&v, &lo, 32);
    __builtin_memcpy((char *)&v + 32, &hi, 32);
    return v;
#endif
}
/* the first n (0 … 15) floats / halves at p as a vector, the other lanes 0, nothing past them read (tinyBLAS's
 * load_partial) */
static inline lanes16 ld16f_part(const uint8_t *p, int n) {
#if defined(__AVX512F__)
    return (lanes16)_mm512_maskz_loadu_ps((__mmask16)((1u << n) - 1u), (const void *)p);
#else
    float b[16] = { 0 };
    __builtin_memcpy(b, p, 4 * (size_t)n);
    return ld16f(b);
#endif
}
static inline lanes16 ld16h_part(const uint8_t *p, int n) {
#if defined(__AVX512F__)
    return (lanes16)_mm512_cvtph_ps(_mm256_maskz_loadu_epi16((__mmask16)((1u << n) - 1u), (const void *)p));
#else
    uint8_t b[32] = { 0 };
    __builtin_memcpy(b, p, 2 * (size_t)n);
    return ld16h(b);
#endif
}
/* 16 bf16 → 16 floats (exact) */
static inline lanes16 ld16b(const uint8_t *p) {
#if defined(NN_NEON)
    const uint16x8_t lo = vreinterpretq_u16_u8(vld1q_u8(p)), hi = vreinterpretq_u16_u8(vld1q_u8(p + 16));
    return (lanes16){ vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(lo), 16)),
                      vreinterpretq_f32_u32(vshll_high_n_u16(lo, 16)),
                      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(hi), 16)),
                      vreinterpretq_f32_u32(vshll_high_n_u16(hi, 16)) };
#else
    v16u16 h;
    __builtin_memcpy(&h, p, 32);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    h = (h >> 8) | (h << 8);
#endif
    const v16u32 u = __builtin_convertvector(h, v16u32) << 16;
    return ld16fb((const uint8_t *)&u);
#endif
}
static inline lanes16 ld16b_part(const uint8_t *p, int n) {
    uint8_t b[32] = { 0 };
    __builtin_memcpy(b, p, 2 * (size_t)n);
    return ld16b(b);
}
/* 8 float lanes (a quantised dot's: "the integer dots", below) and their sum, quants.c's hsum_float_8 ("hsum8":
 * ((a4 + a0) + (a6 + a2)) + ((a5 + a1) + (a7 + a3))), in registers */
#if defined(NN_NEON)
typedef struct { float32x4_t lo, hi; } lanes8;
#else
typedef struct { v8f v; } lanes8;
#endif
static inline float lanes8_sum(const lanes8 *acc) {
#if defined(NN_NEON)
    const float32x4_t s = vaddq_f32(acc->hi, acc->lo);
    const float32x2_t p = vadd_f32(vget_low_f32(s), vget_high_f32(s));   /* (s0 + s2, s1 + s3) */
    return vget_lane_f32(p, 0) + vget_lane_f32(p, 1);
#else
    v4f lo, hi;
    __builtin_memcpy(&lo, &acc->v, 16);
    __builtin_memcpy(&hi, (const char *)&acc->v + 16, 16);
    const v4f s = hi + lo;
    return (s[0] + s[2]) + (s[1] + s[3]);
#endif
}
/* reduce16 of a vector, in registers: its high 8 lanes + its low 8, then hsum8 — the same additions, operands in the
 * same order */
static inline float reduce16v(lanes16 v) {
#if defined(NN_NEON)
    const lanes8 h = { vaddq_f32(v.c, v.a), vaddq_f32(v.d, v.b) };
#else
    v8f lo, hi;
    __builtin_memcpy(&lo, &v, 32);
    __builtin_memcpy(&hi, (const char *)&v + 32, 32);
    const lanes8 h = { hi + lo };
#endif
    return lanes8_sum(&h);
}
/* reduce16v of 16 vectors at once (plan 7.4): out[i] = reduce16v(v[i]), the same additions (h = the high 8 + the low
 * 8, q = h's high 4 + low 4, (q0 + q2) + (q1 + q3)) done 16 lanes at a time: AVX-512's shuffles put the halves, then the
 * quarters, then the pairs of two vectors side by side in one register before each addition. A tile of 4 × 4 dots
 * ends with one of these instead of 16 reductions of one vector each. */
static inline void reduce16x16(const lanes16 *v, float *out) {
#if defined(__AVX512F__)
    __m512 X[8], Y[4], W[2];
    for (int p = 0; p < 8; p++) {   /* [h of v 2p | h of v 2p+1], 8 each */
        const __m512 a = (__m512)v[2 * p], b = (__m512)v[2 * p + 1];
        X[p] = _mm512_add_ps(_mm512_shuffle_f32x4(a, b, 0xEE), _mm512_shuffle_f32x4(a, b, 0x44));
    }
    for (int p = 0; p < 4; p++)     /* [q of v 4p | 4p+1 | 4p+2 | 4p+3], 4 each */
        Y[p] = _mm512_add_ps(_mm512_shuffle_f32x4(X[2 * p], X[2 * p + 1], 0xDD),
                             _mm512_shuffle_f32x4(X[2 * p], X[2 * p + 1], 0x88));
    for (int p = 0; p < 2; p++)     /* per 128-bit lane L: [Y 2p's q0 + q2, its q1 + q3, Y 2p+1's q0 + q2, q1 + q3] */
        W[p] = _mm512_add_ps(_mm512_shuffle_ps(Y[2 * p], Y[2 * p + 1], 0x44), _mm512_shuffle_ps(Y[2 * p], Y[2 * p + 1], 0xEE));
    /* per 128-bit lane L: the sums of vectors 4·0 + L, 4·1 + L, 4·2 + L, 4·3 + L */
    const __m512 R = _mm512_add_ps(_mm512_shuffle_ps(W[0], W[1], 0x88), _mm512_shuffle_ps(W[0], W[1], 0xDD));
    float r[16];
    _mm512_storeu_ps(r, R);
    for (int L = 0; L < 4; L++) for (int p = 0; p < 4; p++) out[4 * p + L] = r[4 * L + p];
#else
    for (int i = 0; i < 16; i++) out[i] = reduce16v(v[i]);
#endif
}

/* ── the float dots ─────────────────────────────────────────────────────────────────────────────────────────────────
 * ggml's lanes held as vectors of 16 (plan 7.2b: in registers, where arrays of floats were loaded and stored on every
 * step; plan 7.3: 16 lanes, ggml's own registers): lane j of ggml's 64 (four AVX-512 registers of 16) is lane j % 16
 * of vector j / 16, so each lane gets the same fused multiply-adds in the same order, and the sums at the end add the
 * same lanes in ggml's order. */

/* 64 lanes of FMA (4 vectors of 16) → one float, as GGML_F32x16_REDUCE adds its four vectors: (0 + 2) + (1 + 3),
 * then reduce16 (attention's vt_lanes stops after the first step, to reduce 16 outputs at once) */
static inline lanes16 fold64(lanes16 s0, lanes16 s1, lanes16 s2, lanes16 s3) { return add16(add16(s0, s2), add16(s1, s3)); }
static inline float reduce64v(lanes16 s0, lanes16 s1, lanes16 s2, lanes16 s3) { return reduce16v(fold64(s0, s1, s2, s3)); }
/* Value i of a row as a float (xf_at, h2f, b2f) and values i … i+15 as a vector (xf16, xh16, xb16), for a row of
 * floats, of halves or of bf16 */
static inline float xf_at(const float *x, int i) { return x[i]; }
static inline lanes16 xf16(const float *x, int i) { return ld16f(x + i); }
static inline lanes16 xh16(const uint8_t *x, int i) { return ld16h(x + 2 * i); }
static inline lanes16 xb16(const uint8_t *x, int i) { return ld16b(x + 2 * i); }

/* The 64 lanes as 4 named vectors, so they stay in registers. LANES64(X16, x, W16, w, i): one step of 64 at value i,
 * X16(x, i) · W16(w, i) 16 values at a time. (Attention's V·p, whose masked positions end the lanes early, keeps its
 * lanes its own way: vt_lanes.) */
#define LANES64_INIT lanes16 s0 = splat16(0), s1 = s0, s2 = s0, s3 = s0
#define LANES64(X16, x, W16, w, i)                                                                                  \
    do {                                                                                                            \
        s0 = fma16(X16(x, (i)), W16(w, (i)), s0); s1 = fma16(X16(x, (i) + 16), W16(w, (i) + 16), s1);               \
        s2 = fma16(X16(x, (i) + 32), W16(w, (i) + 32), s2); s3 = fma16(X16(x, (i) + 48), W16(w, (i) + 48), s3);     \
    } while (0)

/* ggml_vec_dot_f32 (AVX-512): 64 values a step in 4 x 16 FMA lanes, reduced; then the rest in order, in a float —
 * GCC compiled that loop as products rounded and added, except the last (rest mod 4), which it fused. */
static float dot_f32f(const float *x, const float *w, int n) {
    const int np = n & ~63;
    float acc = 0.0f;
    if (np > 0) {
        LANES64_INIT;
        for (int i = 0; i < np; i += 64) LANES64(xf16, x, xf16, w, i);
        acc = reduce64v(s0, s1, s2, s3);
    }
    const int fused = n - ((n - np) & 3);
    for (int i = np; i < fused; i++) acc = acc + x[i] * w[i];
    for (int i = fused; i < n; i++) acc = FMA(x[i], w[i], acc);
    return acc;
}

/* ggml_vec_dot_f16 (AVX-512 without FP16 arithmetic): the halves made floats, 64 a step in 4 x 16 FMA lanes, reduced
 * into a double; the rest, each product a float, added in the double. Written once for an input of halves (dot_f16h)
 * and once for an input already made floats (dot_hf: fp16 → fp32 is exact, so a row converted once gives the same
 * floats as converting it again for every weight row — plan 7.2). */
#define DOT_F16(NAME, XT, XAT, X16)                                                                                 \
    static float NAME(const XT *x, const uint8_t *w, int n) {                                                       \
        const int np = n & ~63;                                                                                     \
        double acc = 0.0;                                                                                           \
        if (np > 0) {                                                                                               \
            LANES64_INIT;                                                                                           \
            for (int i = 0; i < np; i += 64) LANES64(X16, x, xh16, w, i);                                           \
            acc = (double)reduce64v(s0, s1, s2, s3);                                                                \
        }                                                                                                           \
        for (int i = np; i < n; i++) acc += (double)(XAT(x, i) * h2f(w, i));                                        \
        return (float)acc;                                                                                          \
    }
DOT_F16(dot_f16h, uint8_t, h2f, xh16)
DOT_F16(dot_hf, float, xf_at, xf16)

/* An input of halves (f16_row; bf16_row the same of bf16) made floats once, on the stack, when it is at most F16_STACK
 * values (32 KB): else NULL, read as it is. X16(x, i): values i … i+15 as floats; AT(x, i): value i. */
#define F16_STACK 8192
#define HALF_ROW(NAME, X16, AT)                                                                                     \
    static inline const float *NAME(const uint8_t *x, int n, float *buf) {                                          \
        if (n > F16_STACK) return NULL;                                                                             \
        int i = 0;                                                                                                  \
        for (; i + 16 <= n; i += 16) st16f(buf + i, X16(x, i));                                                     \
        for (; i < n; i++) buf[i] = AT(x, i);                                                                       \
        return buf;                                                                                                 \
    }
HALF_ROW(f16_row, xh16, h2f)
HALF_ROW(bf16_row, xb16, b2f)

static float dot_f32(const uint8_t *xb, const uint8_t *wb, int n) {
    return dot_f32f((const float *)xb, (const float *)wb, n);
}

/* ggml_vec_dot_bf16 (AVX512F without BF16 dots): 32 a step in 2 x 16 lanes (GCC fused the code's multiply and add),
 * each reduced and added to a double, the first then the second; the rest as products of floats added in the double.
 * Written once for an input of bf16 (dot_bf16) and once for an input already made floats (dot_bxf: bf16 → fp32 is
 * exact, as for dot_hf). The 2 x 16 lanes as 2 named vectors (registers, as LANES64): c1, c2. */
#define DOT_BF16(NAME, XT, XAT, X16)                                                                                \
    static float NAME(const XT *x, const uint8_t *w, int n) {                                                       \
        lanes16 c1 = splat16(0), c2 = c1;                                                                           \
        int i = 0;                                                                                                  \
        for (; i + 32 <= n; i += 32) {                                                                              \
            c1 = fma16(X16(x, i), xb16(w, i), c1);                                                                  \
            c2 = fma16(X16(x, i + 16), xb16(w, i + 16), c2);                                                        \
        }                                                                                                           \
        double acc = 0.0;                                                                                           \
        acc += (double)reduce16v(c1);                                                                               \
        acc += (double)reduce16v(c2);                                                                               \
        for (; i < n; i++) acc += (double)(XAT(x, i) * b2f(w, i));                                                  \
        return (float)acc;                                                                                          \
    }
DOT_BF16(dot_bf16, uint8_t, b2f, xb16)
DOT_BF16(dot_bxf, float, xf_at, xf16)

/* ── the integer dots of the quantised types ───────────────────────────────────────────────────────────────────────
 * A block's 32 values are held as bytes32 (int8) or ubytes32 (uint8), ggml's 8 lanes as ilanes8 (int32) and lanes8
 * (float, above); ilanes32v is the dot itself. BYTES32(E) is E's formula on 32 bytes — E(r) names each vector's part r:
 * `(q r & 15)` — once for the whole vector, or for each of the two registers. */
#if defined(NN_NEON)
/* arm64 (plan 7.13): 32 bytes and 8 lanes as two named NEON registers each, as lanes16 (above) and for its reason. */
typedef struct { int8x16_t lo, hi; } bytes32;
typedef uint8_t v16u8 __attribute__((vector_size(16)));
typedef struct { v16u8 lo, hi; } ubytes32;
typedef struct { int32x4_t lo, hi; } ilanes8;
#define BYTES32(E) (ubytes32){ E(.lo), E(.hi) }
static inline ubytes32 ld32u(const uint8_t *p) { return (ubytes32){ (v16u8)vld1q_u8(p), (v16u8)vld1q_u8(p + 16) }; }
static inline bytes32 ld32i(const uint8_t *p) {
    return (bytes32){ vld1q_s8((const int8_t *)p), vld1q_s8((const int8_t *)p + 16) };
}
static inline bytes32 as_i8(ubytes32 v) { return (bytes32){ (int8x16_t)v.lo, (int8x16_t)v.hi }; }
static inline ilanes8 zero8i(void) { const int32x4_t z = vdupq_n_s32(0); return (ilanes8){ z, z }; }
static inline ilanes8 ld8i(const int32_t *p) { return (ilanes8){ vld1q_s32(p), vld1q_s32(p + 4) }; }
/* acc + in lane l the 4 products of bytes 4l … 4l+3: sdot where the CPU has it; else the products as int16 (smull,
 * never above 2^14 in size), pairs (saddlp), pairs of pairs (addp). Exact either way. */
static inline int32x4_t sdot4(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    return vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b))),
                                     vpaddlq_s16(vmull_high_s8(a, b))));
#endif
}
#else
typedef v32i8 bytes32;
typedef v32u8 ubytes32;
typedef v8i32 ilanes8;
#define BYTES32(E) E()
static inline ubytes32 ld32u(const uint8_t *p) { ubytes32 v; __builtin_memcpy(&v, p, 32); return v; }
static inline bytes32 ld32i(const uint8_t *p) { return (bytes32)ld32u(p); }
#if !defined(__AVX2__)   /* (AVX2's kernels multiply unsigned by signed bytes; clang warns about an unused function) */
static inline bytes32 as_i8(ubytes32 v) { return (bytes32)v; }
#endif
static inline ilanes8 zero8i(void) { return (ilanes8){ 0 }; }
static inline ilanes8 ld8i(const int32_t *p) { ilanes8 v; __builtin_memcpy(&v, p, 32); return v; }
#endif
/* ilanes32v: the integer sums of 32 products in ggml's 8 AVX2 lanes: lane l = a[4l]·b[4l] + … + a[4l+3]·b[4l+3] — a the
 * weights' values (int8, or 0..63), b the input's (Q8_0 / Q8_K: −127..127, never −128). Integer sums are exact, so
 * they are taken in whatever order is fastest.
 * - AVX2: ggml's own mul_sum_i8_pairs — |a| times b with a's sign (sign), pairs to int16 (maddubs), pairs of those to
 *   int32 (madd). maddubs saturates only for a pair of −128 weights against a pair of −128 inputs (2·128·128), and
 *   the input is never −128: exact. With AVX-512 VNNI (or AVX-VNNI), as ggml's mul_sum_us8_pairs_float there: the
 *   four products of a lane summed into an int32 by one dpbusd, which never saturates.
 * - NEON: sdot4.
 * - Else: the 32 products as int16, then each pair (the two int16 halves of an int32, sign-extended: the sum is the
 *   same on either byte order), then each pair of pairs (the halves of an int64). Shifts left are done unsigned (no
 *   signed overflow). */
static inline ilanes8 ilanes32v(bytes32 va, bytes32 vb) {
#if defined(__AVX2__)
    const __m256i a = (__m256i)va, b = (__m256i)vb;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return (v8i32)_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
#elif defined(__AVXVNNI__)
    return (v8i32)_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
#else
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
    return (v8i32)_mm256_madd_epi16(p16, _mm256_set1_epi16(1));
#endif
#elif defined(NN_NEON)
    const int32x4_t z = vdupq_n_s32(0);
    return (ilanes8){ sdot4(z, va.lo, vb.lo), sdot4(z, va.hi, vb.hi) };
#else
    const v32i16 p = __builtin_convertvector(va, v32i16) * __builtin_convertvector(vb, v32i16);
    const v16i32 h = (v16i32)p;
    const v16i32 s2 = ((v16i32)((v16u32)h << 16) >> 16) + (h >> 16);
    const v8i64 h2 = (v8i64)s2;
    return __builtin_convertvector(((v8i64)((v8u64)h2 << 32) >> 32) + (h2 >> 32), v8i32);
#endif
}
/* their sum */
static inline int ilanes_sum(ilanes8 v) {
#if defined(NN_NEON)
    return vaddvq_s32(vaddq_s32(v.lo, v.hi));
#else
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
#endif
}
/* acc + the lanes times a scale; mla2: a scale for each half, s0 lanes 0-3, s1 lanes 4-7 (evaluated more than once).
 * Macros where the vector is one: as functions, inlined, they cost IQ4_XS's dot 5 % (GCC 16 on x86-64 keeps the scales'
 * parts in the stack then) */
#if defined(NN_NEON)
static inline ilanes8 ilanes_mla(ilanes8 acc, ilanes8 v, int s) {
    return (ilanes8){ vmlaq_n_s32(acc.lo, v.lo, s), vmlaq_n_s32(acc.hi, v.hi, s) };
}
static inline ilanes8 ilanes_mla2(ilanes8 acc, ilanes8 v, int s0, int s1) {
    return (ilanes8){ vmlaq_n_s32(acc.lo, v.lo, s0), vmlaq_n_s32(acc.hi, v.hi, s1) };
}
#else
#define ilanes_mla(acc, v, s) ((acc) + (v) * (s))
#define ilanes_mla2(acc, v, s0, s1) ((acc) + (v) * (ilanes8){ s0, s0, s0, s0, s1, s1, s1, s1 })
#endif

/* ggml's 8 float lanes of a quantised dot (lanes8; their sum: lanes8_sum, above). lanes8_fma adds d · (a block's 8
 * integer lane sums) to each lane by FMA. FMA lane by lane on vector operands is lowered to one vector fused
 * multiply-add (or to libm's fmaf where the CPU has none: still one rounding). */
static inline void lanes8_fma(lanes8 *acc, float d, ilanes8 q) {
#if defined(NN_NEON)
    acc->lo = vfmaq_n_f32(acc->lo, vcvtq_f32_s32(q.lo), d);
    acc->hi = vfmaq_n_f32(acc->hi, vcvtq_f32_s32(q.hi), d);
#else
    const v8f qf = __builtin_convertvector(q, v8f);
    v8f r;
    for (int l = 0; l < 8; l++) r[l] = FMA(d, qf[l], acc->v[l]);
    acc->v = r;
#endif
}
static inline lanes8 lanes8_add(lanes8 x, lanes8 y) {
#if defined(NN_NEON)
    return (lanes8){ vaddq_f32(x.lo, y.lo), vaddq_f32(x.hi, y.hi) };
#else
    return (lanes8){ x.v + y.v };
#endif
}

/* A Q8_0 weight block's 32 values (int8, after its fp16 scale) */
static inline bytes32 q8_0_values(const uint8_t *w) { return ld32i(w + 2); }

/* Q5_0's 32 values (−16 … 15) from its 16 bytes of nibbles and 32 high bits, in registers (a 32-byte load would read
 * past the block; two 16-byte halves joined through memory stall the load): the nibbles as four 64-bit words {q0, q1,
 * q0 >> 4, q1 >> 4} masked by 15 — a word shifted right by 4 moves each byte's high nibble to its low nibble — and,
 * where byte j's 5th bit (qh's bit j) is clear, 0xf0 or'ed in: the nibble − 16 as an int8, as ggml does it. Each byte
 * of qh repeated 8 times, one bit tested per byte. Both the same on either byte order. */
static inline bytes32 q5_0_values(const uint8_t *w) {
#if defined(NN_NEON)
    /* (each byte of qh spread over 8 bytes by tbl, one bit of each tested by tst: 0 where it is clear) */
    static const uint8_t SPREAD[32] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3 };
    static const uint8_t BIT[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    uint32_t qh;
    __builtin_memcpy(&qh, w + 2, 4);
    const uint8x16_t h = vreinterpretq_u8_u32(vdupq_n_u32(qh)), bit = vld1q_u8(BIT), q = vld1q_u8(w + 6);
    const uint8x16_t set0 = vtstq_u8(vqtbl1q_u8(h, vld1q_u8(SPREAD)), bit);
    const uint8x16_t set1 = vtstq_u8(vqtbl1q_u8(h, vld1q_u8(SPREAD + 16)), bit);
    const uint8x16_t f0 = vdupq_n_u8(0xf0);
    return (bytes32){ vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q, vdupq_n_u8(15)), vbicq_u8(f0, set0))),
                      vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q, 4), vbicq_u8(f0, set1))) };
#elif defined(__AVX2__)
    /* (AVX2: ggml's bytes_from_nibbles_32 and bytes_from_bits_32 — qh read as a little-endian word, as x86 is; each
     * byte of qh spread over 8 bytes by a shuffle, all other bits set, compared with all ones) */
    uint32_t qh;
    __builtin_memcpy(&qh, w + 2, 4);
    const __m128i t = _mm_loadu_si128((const __m128i *)(const void *)(w + 6));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t, 4), t), _mm256_set1_epi8(15));
    const __m256i spread = _mm256_shuffle_epi8(_mm256_set1_epi32((int)qh),
        _mm256_setr_epi64x(0, 0x0101010101010101ll, 0x0202020202020202ll, 0x0303030303030303ll));
    const __m256i set = _mm256_cmpeq_epi8(_mm256_or_si256(spread, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfell)),
                                          _mm256_set1_epi64x(-1));
    return (v32i8)_mm256_or_si256(nib, _mm256_andnot_si256(set, _mm256_set1_epi8((char)0xf0)));
#else
    uint64_t q0, q1;
    __builtin_memcpy(&q0, w + 6, 8);
    __builtin_memcpy(&q1, w + 14, 8);
    const v4u64 nib = { q0, q1, q0 >> 4, q1 >> 4 };
    v4u64 rep = { w[2], w[3], w[4], w[5] };
    rep |= rep << 8;
    rep |= rep << 16;
    rep |= rep << 32;
    const v32u8 m = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
                      1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const v32i8 clear = ((v32u8)rep & m) == 0;   /* (a typed mask: the comparison rule, under "vectors") */
    return (v32i8)(((v32u8)nib & 15) | ((v32u8)clear & 0xf0));
#endif
}
/* Q4_0's 32 values (−8 … 7) from its 16 bytes of nibbles (after its fp16 scale): q5_0_values' nibbles, minus 8 (AVX2:
 * ggml's bytes_from_nibbles_32 and sub_epi8 of 8) */
static inline bytes32 q4_0_values(const uint8_t *w) {
#if defined(NN_NEON)
    const uint8x16_t q = vld1q_u8(w + 2);
    const int8x16_t e = vdupq_n_s8(8);
    return (bytes32){ vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), e),
                      vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), e) };
#elif defined(__AVX2__)
    const __m128i t = _mm_loadu_si128((const __m128i *)(const void *)(w + 2));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t, 4), t), _mm256_set1_epi8(15));
    return (v32i8)_mm256_sub_epi8(nib, _mm256_set1_epi8(8));
#else
    uint64_t q0, q1;
    __builtin_memcpy(&q0, w + 2, 8);
    __builtin_memcpy(&q1, w + 10, 8);
    const v4u64 nib = { q0, q1, q0 >> 4, q1 >> 4 };
    return (v32i8)((v32u8)nib & 15) - 8;
#endif
}

/* Q4_K's 6-bit scale and min of group j (0..7) from its 12 bytes (ggml's get_scale_min_k4). */
static inline void scale_min_k4(int j, const uint8_t *q, int *sc, int *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static inline float q8k_d(const uint8_t *x) { float d; __builtin_memcpy(&d, x, 4); return d; }
/* Q8_K's sum of its 16 values 16j … 16j + 15 */
static inline int q8k_bsum(const uint8_t *x, int j) { return (int16_t)rd16(x + 4 + QK_K + 2 * j); }

/* A Q4_K or Q5_K block's 8 scales and mins (the same 12 bytes, from w + 4), for q4k_block and q5k_block. */
#if defined(__AVX2__)
/* ggml's own code: the 12 bytes unpacked as four words (its utmp). Returns the scales, int16 0-7 in each half; *mins:
 * the mins times the input's group sums (each two of Q8_K's sums of 16), by one madd — lane k = min(2k)·sum(2k) +
 * min(2k+1)·sum(2k+1) */
static inline __m256i k4_scales_mins(const uint8_t *w, const uint8_t *x, __m128i *mins) {
    uint32_t u[4];
    __builtin_memcpy(u, w + 4, 12);
    u[3] = ((u[2] >> 4) & 0x0f0f0f0fu) | (((u[1] >> 6) & 0x03030303u) << 4);
    const uint32_t a = u[1] & 0x3f3f3f3fu;
    u[1] = (u[2] & 0x0f0f0f0fu) | (((u[0] >> 6) & 0x03030303u) << 4);
    u[2] = a;
    u[0] &= 0x3f3f3f3fu;
    /* (int16: scales 0-7, then mins 0-7) */
    const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int)u[3], (int)u[2], (int)u[1], (int)u[0]));
    const __m256i bs = _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + QK_K));
    const __m128i gsum = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
    *mins = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), gsum);
    const __m128i sc = _mm256_castsi256_si128(ms);
    return _mm256_set_m128i(sc, sc);
}
/* group g's scale in every int16: its two bytes, 2g and 2g + 1, picked by the shuffle */
static inline __m256i k4_scale(__m256i scales, int g) {
    return _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short)(((2 * g + 1) << 8) | (2 * g))));
}
#else
static inline void k4_scales(const uint8_t *w, int *sc, int *mn) {
    for (int g = 0; g < 8; g++) scale_min_k4(g, w + 4, &sc[g], &mn[g]);
}
#endif

/* A Q4_K block's groups 2k (lo) and 2k + 1 (hi), 32 values each, 0..15 */
static inline void q4k_values(const uint8_t *w, int k, ubytes32 *lo, ubytes32 *hi) {
    const ubytes32 q = ld32u(w + 16 + 32 * k);
    #define LO(r) (q r & 15)
    #define HI(r) (q r >> 4)
    *lo = BYTES32(LO);
    *hi = BYTES32(HI);
    #undef LO
    #undef HI
}
/* One Q4_K block against one Q8_K block, exact: its 8 integer lanes (ggml_vec_dot_q4_K_q8_K's), lane l the sum over
 * the 8 groups of 32 of scale · (values 4l … 4l+3 of the group, times the input's) — 64 values are 32 bytes, the low
 * nibbles group 2k, the high ones group 2k+1 — and the mins' 4 lanes, lane k = min(2k)·sum(2k) + min(2k+1)·sum(2k+1)
 * (a group's input sum: two of Q8_K's sums of 16). AVX2 (plan 7.2b): ggml's own code — the scales and the mins' lanes
 * by k4_scales_mins, the nibbles times the input by maddubs (values 0..15: no sign trick, no saturation), each lane
 * pair times its group's scale by madd. */
static inline ilanes8 q4k_block(const uint8_t *w, const uint8_t *x, v4i32 *mins) {
#if defined(__AVX2__)
    v8i32 pk[4];
    __m128i mprod;
    const __m256i scales = k4_scales_mins(w, x, &mprod);
    *mins = (v4i32)mprod;
    const __m256i m4 = _mm256_set1_epi8(15);
    for (int k = 0; k < 4; k++) {
        const __m256i sl = k4_scale(scales, 2 * k), sh = k4_scale(scales, 2 * k + 1);
        const __m256i q4 = _mm256_loadu_si256((const __m256i *)(const void *)(w + 16 + 32 * k));
        const __m256i lo = _mm256_and_si256(q4, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q4, 4), m4);
        const __m256i pl = _mm256_madd_epi16(sl, _mm256_maddubs_epi16(lo,
                               _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + 64 * k))));
        const __m256i ph = _mm256_madd_epi16(sh, _mm256_maddubs_epi16(hi,
                               _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + 64 * k + 32))));
        pk[k] = (v8i32)_mm256_add_epi32(pl, ph);
    }
    return (pk[0] + pk[1]) + (pk[2] + pk[3]);
#else
    int sc[8], mn[8];
    k4_scales(w, sc, mn);
    v4i32 m;
    for (int i = 0; i < 4; i++)
        m[i] = mn[2 * i] * (q8k_bsum(x, 4 * i) + q8k_bsum(x, 4 * i + 1))
             + mn[2 * i + 1] * (q8k_bsum(x, 4 * i + 2) + q8k_bsum(x, 4 * i + 3));
    *mins = m;
    ilanes8 lane = zero8i();
    for (int k = 0; k < 4; k++) {
        ubytes32 lo, hi;
        q4k_values(w, k, &lo, &hi);
        lane = ilanes_mla(lane, ilanes32v(as_i8(lo), ld32i(x + 4 + 64 * k)), sc[2 * k]);
        lane = ilanes_mla(lane, ilanes32v(as_i8(hi), ld32i(x + 4 + 64 * k + 32)), sc[2 * k + 1]);
    }
    return lane;
#endif
}

/* weights Q4_K, input Q8_K (ggml_vec_dot_q4_K_q8_K, AVX2): per block d = dy·d, dmin = −dy·dmin; 8 float lanes, each the
 * block's integer lane (q4k_block); 4 lanes for its mins; both by FMA; hsum8 of the first plus (0 + 2) + (1 + 3) of
 * the second */
static float dot_q4_k(const uint8_t *x, const uint8_t *w, int n) {
    lanes8 acc = { 0 };
    float accm[4] = { 0, 0, 0, 0 };
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q4_K_BYTES) {
        const float dy = q8k_d(x);
        const float d = dy * f16s(w), dmin = -dy * f16s(w + 2);
        v4i32 mins;
        const ilanes8 lane = q4k_block(w, x, &mins);
        for (int m = 0; m < 4; m++) accm[m] = FMA(dmin, (float)mins[m], accm[m]);
        lanes8_fma(&acc, d, lane);
    }
    return lanes8_sum(&acc) + ((accm[0] + accm[2]) + (accm[1] + accm[3]));
}

/* weights Q4_K repacked 8 rows at a time — what llama.cpp runs for a Q4_K matmul weight whose row count is a multiple
 * of 8: one lane per weight row; the exact integers isum = Σ scale·dot and imin = Σ min·(the group's input sum) over
 * `per` groups of 32, then acc = FMA(isum, d·dy, acc) and accm = FMA(imin, dmin·dy, accm); the row's value acc − accm.
 * ggml_gemv_q4_K_8x8_q8_K (one input row) takes a whole block per FMA (per = 8); ggml_gemm_q4_K_8x8_q8_K (four input
 * rows at a time, AVX-512 and AVX2 alike) one pair of groups (per = 2). The gemm reads its input from
 * ggml_quantize_mat_q8_K_4x8, which differs from quantize_row_q8_K only when +amax and −amax are both in a block: it
 * takes the positive one where the row quantiser takes the first. That negates q, d and the sums exactly (nearest even
 * is symmetric), and every product here has one factor from q or the sums and one from d: the floats are the same.
 * (The gemm: the K-quant tiles, below; the gemv: q4_kx8_gemv8.) */

/* 8 fp16 (numbers, not a file's little-endian bytes) → 8 floats (exact): ld8h's instructions where the CPU has them
 * (little-endian, so the same), else f16_to_f32 lane by lane */
static inline v8f f16x8(const uint16_t *h) {
#if defined(__F16C__) || defined(NN_NEON)
    return ld8h((const uint8_t *)h);
#else
    v8f f;
    for (int i = 0; i < 8; i++) f[i] = f16_to_f32(h[i]);
    return f;
#endif
}

/* The gemv (per = 8: a whole block per FMA) for 8 weight rows at once (plan 7.2b: what ggml's repacked gemv gains from
 * its layout, without repacking): per block, each row's integers from q4k_block — isum the sum of its lanes, imin of
 * its mins (exact, so any grouping gives them) — and the floats of row r in lane r, each lane exactly one row's
 * operations: dd = d·dy, dm = dmin·dy, acc = FMA(isum, dd, acc), accm = FMA(imin, dm, accm), out = acc − accm.
 * w: the first row; wrow: the bytes of a row.
 * (It reads each row straight through, GEMV8_CHUNK blocks at a time — the integers into small arrays — then
 * takes the chunk's floats block by block: 8 rows read side by side in blocks of 144 bytes defeat the hardware's
 * prefetch, and weights come from memory)
 * GEMV8_FN(NAME, WBYTES, DOFF, INTS) defines NAME_gemv8 for weight blocks of WBYTES bytes with fp16 d and dmin at
 * DOFF and DOFF + 2; INTS sets isum[b][r] and imin[b][r] from weight block wr and input block xb (Q2_K's: q2_kx8_gemv8,
 * after q2k_lanes — ggml_gemv_q2_K_8x8_q8_K, a whole block per FMA too). */
#define GEMV8_CHUNK 16
#define GEMV8_FN(NAME, WBYTES, DOFF, INTS)                                                                          \
    static void NAME##_gemv8(const uint8_t *x, const uint8_t *w, size_t wrow, int n, float *out) {                  \
        v8f acc = { 0 }, accm = { 0 };                                                                              \
        const int nb = n / QK_K;                                                                                    \
        for (int b0 = 0; b0 < nb; b0 += GEMV8_CHUNK) {                                                              \
            const int c = nb - b0 < GEMV8_CHUNK ? nb - b0 : GEMV8_CHUNK;                                            \
            v8i32 isum[GEMV8_CHUNK], imin[GEMV8_CHUNK];                                                             \
            uint16_t dh[GEMV8_CHUNK][8], mh[GEMV8_CHUNK][8];                                                        \
            for (int r = 0; r < 8; r++) {                                                                           \
                const uint8_t *wr = w + (size_t)r * wrow + (size_t)b0 * (WBYTES), *xb = x + (size_t)b0 * Q8_K_BYTES; \
                for (int b = 0; b < c; b++, wr += (WBYTES), xb += Q8_K_BYTES) {                                     \
                    INTS                                                                                            \
                    dh[b][r] = rd16(wr + (DOFF));                                                                   \
                    mh[b][r] = rd16(wr + (DOFF) + 2);                                                               \
                }                                                                                                   \
            }                                                                                                       \
            for (int b = 0; b < c; b++) {                                                                           \
                const float dy = q8k_d(x + (size_t)(b0 + b) * Q8_K_BYTES);                                          \
                const v8f dd = f16x8(dh[b]) * dy, dm = f16x8(mh[b]) * dy;                                           \
                const v8f fi = __builtin_convertvector(isum[b], v8f), fm = __builtin_convertvector(imin[b], v8f);   \
                v8f a, am;                                                                                          \
                for (int l = 0; l < 8; l++) { a[l] = FMA(fi[l], dd[l], acc[l]); am[l] = FMA(fm[l], dm[l], accm[l]); } \
                acc = a;                                                                                            \
                accm = am;                                                                                          \
            }                                                                                                       \
        }                                                                                                           \
        const v8f r = acc - accm;                                                                                   \
        __builtin_memcpy(out, &r, 32);                                                                              \
    }
GEMV8_FN(q4_kx8, Q4_K_BYTES, 0,
    v4i32 mins;
    isum[b][r] = ilanes_sum(q4k_block(wr, xb, &mins));
    imin[b][r] = (mins[0] + mins[1]) + (mins[2] + mins[3]);)

/* A Q6_K block's half h (0, 1): its 4 runs of 32 values, 0..63 */
static inline void q6k_values(const uint8_t *w, int h, ubytes32 v[4]) {
    const ubytes32 ql0 = ld32u(w + 64 * h), ql1 = ld32u(w + 64 * h + 32), qh = ld32u(w + 128 + 32 * h);
    #define V0(r) ((ql0 r & 15) | ((qh r & 3) << 4))
    #define V1(r) ((ql1 r & 15) | (((qh r >> 2) & 3) << 4))
    #define V2(r) ((ql0 r >> 4) | (((qh r >> 4) & 3) << 4))
    #define V3(r) ((ql1 r >> 4) | ((qh r >> 6) << 4))
    v[0] = BYTES32(V0);
    v[1] = BYTES32(V1);
    v[2] = BYTES32(V2);
    v[3] = BYTES32(V3);
    #undef V0
    #undef V1
    #undef V2
    #undef V3
}
/* A Q6_K block's 8 integer lanes against a Q8_K block: lane l the sum over the 8 runs of 32 of scale · (values
 * 4l … 4l+3 of the run, times the input's) — lanes 0-3 take the run's first scale, 4-7 its second — minus
 * 32·(scale(2l)·sum(2l) + scale(2l+1)·sum(2l+1)) of Q8_K's sums of 16. The values are taken 0..63 (the −32 comes from
 * the input's sums): each 128 take 64 ql bytes and 32 qh bytes; run k (0..3) of a half is ql[32(k&1) …]'s low (k < 2)
 * or high nibbles with qh's bits 2k, 2k+1 above them. AVX2 (plan 7.2b): ggml's own code — the values times the input by
 * maddubs (0..63: no saturation), each lane pair times its scale by madd (the scales picked by a shuffle), the sums'
 * part by one madd shifted left by 5. */
static inline ilanes8 q6k_lanes(const uint8_t *w, const uint8_t *x) {
#if defined(__AVX2__)
    const __m128i sc = _mm_loadu_si128((const __m128i *)(const void *)(w + 192));
    const __m256i bs = _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + QK_K));
    const __m256i m15 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3);
    __m256i sumi = _mm256_setzero_si256();
    for (int h = 0; h < 2; h++) {
        const __m256i ql0 = _mm256_loadu_si256((const __m256i *)(const void *)(w + 64 * h));
        const __m256i ql1 = _mm256_loadu_si256((const __m256i *)(const void *)(w + 64 * h + 32));
        const __m256i qh = _mm256_loadu_si256((const __m256i *)(const void *)(w + 128 + 32 * h));
        const __m256i v[4] = {
            _mm256_or_si256(_mm256_and_si256(ql0, m15), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)),
            _mm256_or_si256(_mm256_and_si256(ql1, m15), _mm256_slli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8(12)), 2)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m15), _mm256_and_si256(qh, _mm256_set1_epi8(48))),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m15),
                            _mm256_srli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8((char)0xc0)), 2)),
        };
        for (int k = 0; k < 4; k++) {
            const int r = 4 * h + k;
            /* (int16 0-7 the run's first scale, 8-15 its second) */
            const __m256i s = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc,
                _mm_set_epi64x((long long)(0x0101010101010101ull * (unsigned)(2 * r + 1)),
                               (long long)(0x0101010101010101ull * (unsigned)(2 * r)))));
            const __m256i p16 = _mm256_maddubs_epi16(v[k],
                _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + 32 * r)));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s, p16));
        }
    }
    return (v8i32)_mm256_sub_epi32(sumi, _mm256_slli_epi32(_mm256_madd_epi16(bs, _mm256_cvtepi8_epi16(sc)), 5));
#else
    const int8_t *sc = (const int8_t *)(w + 192);
    int32_t m[8];
    for (int l = 0; l < 8; l++) m[l] = sc[2 * l] * q8k_bsum(x, 2 * l) + sc[2 * l + 1] * q8k_bsum(x, 2 * l + 1);
    ilanes8 lane = ilanes_mla(zero8i(), ld8i(m), -32);
    for (int h = 0; h < 2; h++) {
        ubytes32 v[4];
        q6k_values(w, h, v);
        for (int k = 0; k < 4; k++) {
            const int r = 4 * h + k;
            lane = ilanes_mla2(lane, ilanes32v(as_i8(v[k]), ld32i(x + 4 + 32 * r)), sc[2 * r], sc[2 * r + 1]);
        }
    }
    return lane;
#endif
}

/* weights Q6_K, input Q8_K (ggml_vec_dot_q6_K_q8_K, AVX2): per block d = dy·d; ggml's 8 float lanes, each the block's
 * integer lane (q6k_lanes) by FMA; hsum8 */
static float dot_q6_k(const uint8_t *x, const uint8_t *w, int n) {
    lanes8 acc = { 0 };
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q6_K_BYTES)
        lanes8_fma(&acc, q8k_d(x) * f16s(w + 208), q6k_lanes(w, x));
    return lanes8_sum(&acc);
}

/* Q3_K's 16 scales of 16 values, each its 6 bits − 32: scale i's low 4 bits are byte i % 8's nibble i / 8, its high
 * 2 bits byte 8 + i % 4's bits 2·(i / 4) (ggml's kmask unpack of the 12 bytes, written per byte: any endianness) */
static inline void q3k_scales(const uint8_t *w, int8_t sc[16]) {
    const uint8_t *s = w + 96;
    for (int i = 0; i < 16; i++)
        sc[i] = (int8_t)((((s[i % 8] >> (4 * (i / 8))) & 15) | (((s[8 + i % 4] >> (2 * (i / 4))) & 3) << 4)) - 32);
}

/* The values of half h (0, 1) of a block's 256, 4 runs of 32 (as q6k_values; all 4 before they are used: GCC keeps the
 * generic code's vectors in registers then, 1.3–1.4 times as fast without AVX2). Q2_K: run k is qs[32h …]'s bits 2k,
 * 2k + 1, 0..3 */
static inline void q2k_values(const uint8_t *w, int h, ubytes32 v[4]) {
    const ubytes32 q = ld32u(w + 16 + 32 * h);
    #define V(r) ((q r >> (2 * k)) & 3)
    for (int k = 0; k < 4; k++) v[k] = BYTES32(V);
    #undef V
}
/* Q3_K: the same bits of its qs, and hmask's bit 4h + k as 4: the values plus 4, 0..7 */
static inline void q3k_values(const uint8_t *w, int h, ubytes32 v[4]) {
    const ubytes32 hm = ld32u(w), q = ld32u(w + 32 + 32 * h);
    #define V(r) (((q r >> (2 * k)) & 3) | (((hm r >> (4 * h + k)) & 1) << 2))
    for (int k = 0; k < 4; k++) v[k] = BYTES32(V);
    #undef V
}

/* A Q3_K block's 8 integer lanes against a Q8_K block: lane l the sum over the 8 runs of 32 of scale · (values
 * 4l … 4l+3 of the run, times the input's) — lanes 0-3 take the run's first scale, 4-7 its second. Run 4j + k (j the
 * half of 128, k 0..3) is qs[32j …]'s bits 2k, 2k+1 minus 4 where hmask's bit 4j + k is clear: each value −4 … 3
 * in its own lane (ggml subtracts the 4 value by value, unlike Q6_K's 32 from the input's sums). AVX2: ggml's own
 * code (ggml_vec_dot_q3_K_q8_K) — the 2 bits and the 4 each times the input by maddubs, subtracted, each lane pair
 * times its scale by madd (the scales picked by a shuffle, as q6k_lanes picks them). */
static inline ilanes8 q3k_lanes(const uint8_t *w, const uint8_t *x) {
#if defined(__AVX2__)
    uint32_t aux[3];
    __builtin_memcpy(aux, w + 96, 12);
    const uint32_t k1 = 0x03030303, k2 = 0x0f0f0f0f;
    const __m128i sc = _mm_sub_epi8(_mm_set_epi32((int)(((aux[1] >> 4) & k2) | (((aux[2] >> 6) & k1) << 4)),
                                                  (int)(((aux[0] >> 4) & k2) | (((aux[2] >> 4) & k1) << 4)),
                                                  (int)((aux[1] & k2) | (((aux[2] >> 2) & k1) << 4)),
                                                  (int)((aux[0] & k2) | ((aux[2] & k1) << 4))),
                                    _mm_set1_epi8(32));
    const __m256i hb = _mm256_loadu_si256((const __m256i *)(const void *)w);
    const __m256i m3 = _mm256_set1_epi8(3), one = _mm256_set1_epi8(1);
    __m256i sumi = _mm256_setzero_si256();
    for (int j = 0; j < 2; j++) {
        const __m256i q = _mm256_loadu_si256((const __m256i *)(const void *)(w + 32 + 32 * j));
        for (int k = 0; k < 4; k++) {
            const int r = 4 * j + k;
            const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(q, 2 * k), m3);
            /* (4 where hmask's bit r is clear: ~hmask & (1 << r) moved to bit 0 of each byte, then times 4) */
            const __m256i h4 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hb, _mm256_slli_epi16(one, r)), r), 2);
            const __m256i x8 = _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + 32 * r));
            const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(lo, x8), _mm256_maddubs_epi16(h4, x8));
            const __m256i s = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc,
                _mm_set_epi64x((long long)(0x0101010101010101ull * (unsigned)(2 * r + 1)),
                               (long long)(0x0101010101010101ull * (unsigned)(2 * r)))));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s, p16));
        }
    }
    return (v8i32)sumi;
#else
    int8_t sc[16];
    q3k_scales(w, sc);
    ilanes8 lane = zero8i();
    for (int h = 0; h < 2; h++) {
        ubytes32 v[4];
        q3k_values(w, h, v);
        for (int k = 0; k < 4; k++) {
            const int i = 4 * h + k;
            const ubytes32 u = v[k];
            #define V(r) (u r - 4)
            lane = ilanes_mla2(lane, ilanes32v(as_i8(BYTES32(V)), ld32i(x + 4 + 32 * i)), sc[2 * i], sc[2 * i + 1]);
            #undef V
        }
    }
    return lane;
#endif
}

/* weights Q3_K, input Q8_K (ggml_vec_dot_q3_K_q8_K, AVX2): per block d = dy·d; ggml's 8 float lanes, each the block's
 * integer lane (q3k_lanes) by FMA; hsum8 */
static float dot_q3_k(const uint8_t *x, const uint8_t *w, int n) {
    lanes8 acc = { 0 };
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q3_K_BYTES)
        lanes8_fma(&acc, q8k_d(x) * f16s(w + 108), q3k_lanes(w, x));
    return lanes8_sum(&acc);
}

/* A Q2_K block's 8 integer lanes against a Q8_K block (as q3k_lanes): run r = 4j + k is qs[32j …]'s bits 2k, 2k+1
 * (0..3), lanes 0-3 times scale 2r (its byte's low nibble), 4-7 times scale 2r + 1. AVX2: ggml's own code
 * (ggml_vec_dot_q2_K_q8_K) — the values times the input by maddubs, each lane pair times its scale by madd (the
 * scales picked by a shuffle, as q3k_lanes picks them). */
static inline ilanes8 q2k_lanes(const uint8_t *w, const uint8_t *x) {
#if defined(__AVX2__)
    const __m128i sc = _mm_and_si128(_mm_loadu_si128((const __m128i *)(const void *)w), _mm_set1_epi8(15));
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256i sumi = _mm256_setzero_si256();
    for (int j = 0; j < 2; j++) {
        const __m256i q = _mm256_loadu_si256((const __m256i *)(const void *)(w + 16 + 32 * j));
        for (int k = 0; k < 4; k++) {
            const int r = 4 * j + k;
            const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(q, 2 * k), m3);
            const __m256i x8 = _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + 32 * r));
            const __m256i s = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc,
                _mm_set_epi64x((long long)(0x0101010101010101ull * (unsigned)(2 * r + 1)),
                               (long long)(0x0101010101010101ull * (unsigned)(2 * r)))));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s, _mm256_maddubs_epi16(lo, x8)));
        }
    }
    return (v8i32)sumi;
#else
    ilanes8 lane = zero8i();
    for (int h = 0; h < 2; h++) {
        ubytes32 v[4];
        q2k_values(w, h, v);
        for (int k = 0; k < 4; k++) {
            const int i = 4 * h + k;
            lane = ilanes_mla2(lane, ilanes32v(as_i8(v[k]), ld32i(x + 4 + 32 * i)), w[2 * i] & 15, w[2 * i + 1] & 15);
        }
    }
    return lane;
#endif
}
/* Q2_K's mins against the input's sums of 16, as ggml's one madd: lane l = min(2l)·sum(2l) + min(2l+1)·sum(2l+1) */
static inline ilanes8 q2k_mins(const uint8_t *w, const uint8_t *x) {
    int32_t m[8];
    for (int l = 0; l < 8; l++)
        m[l] = (w[2 * l] >> 4) * q8k_bsum(x, 2 * l) + (w[2 * l + 1] >> 4) * q8k_bsum(x, 2 * l + 1);
    return ld8i(m);
}

/* weights Q2_K, input Q8_K (ggml_vec_dot_q2_K_q8_K, AVX2): per block ggml's 8 float lanes take the mins first —
 * FMA(−dy·dmin, the mins' lane) — then FMA(dy·d, the block's lane); hsum8 */
static float dot_q2_k(const uint8_t *x, const uint8_t *w, int n) {
    lanes8 acc = { 0 };
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q2_K_BYTES) {
        const float dy = q8k_d(x);
        lanes8_fma(&acc, -dy * f16s(w + 82), q2k_mins(w, x));
        lanes8_fma(&acc, dy * f16s(w + 80), q2k_lanes(w, x));
    }
    return lanes8_sum(&acc);
}
/* Q2_K repacked (AVX-512 builds of ggml repack a Q2_K matmul weight whose row count is a multiple of 8): the gemv
 * a whole block per FMA pair, as Q4_K's (the gemm: q2_kx8g, 8 groups of 16 per FMA pair) */
GEMV8_FN(q2_kx8, Q2_K_BYTES, 80,
    isum[b][r] = ilanes_sum(q2k_lanes(wr, xb));
    imin[b][r] = ilanes_sum(q2k_mins(wr, xb));)

/* IQ4_NL's and IQ4_XS's 16 levels (ggml's kvalues_iq4nl) */
static const int8_t KVALUES_IQ4[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
/* 16 bytes of 4-bit codes → their 32 levels, the low nibbles' first, then the high ones' (an IQ4_XS group, an IQ4_NL
 * block). AVX2: ggml's pshufb of the table; NEON: tbl; else one by one. */
static inline bytes32 iq4_levels(const uint8_t *q) {
#if defined(__AVX2__)
    const __m128i t = _mm_loadu_si128((const __m128i *)(const void *)KVALUES_IQ4), m4 = _mm_set1_epi8(15);
    const __m128i b = _mm_loadu_si128((const __m128i *)(const void *)q);
    return (v32i8)_mm256_set_m128i(_mm_shuffle_epi8(t, _mm_and_si128(_mm_srli_epi16(b, 4), m4)),
                                   _mm_shuffle_epi8(t, _mm_and_si128(b, m4)));
#elif defined(NN_NEON)
    const int8x16_t t = vld1q_s8(KVALUES_IQ4);
    const uint8x16_t b = vld1q_u8(q);
    return (bytes32){ vqtbl1q_s8(t, vandq_u8(b, vdupq_n_u8(15))), vqtbl1q_s8(t, vshrq_n_u8(b, 4)) };
#else
    v32i8 o;
    for (int i = 0; i < 16; i++) {
        o[i] = KVALUES_IQ4[q[i] & 15];
        o[16 + i] = KVALUES_IQ4[q[i] >> 4];
    }
    return o;
#endif
}
/* An IQ4_NL weight block's 32 values (its levels, after its fp16 scale; tinyBLAS's load(block_iq4_nl)) */
static inline bytes32 iq4_nl_values(const uint8_t *w) { return iq4_levels(w + 2); }
/* IQ4_XS's scale of group g (0..7): ls − 32, ls's low 4 bits scales_l[g / 2]'s nibble g % 2, its high 2 bits
 * scales_h's bits 2g (ggml's extraction, per byte: any endianness) */
static inline int iq4xs_scale(const uint8_t *w, int g) {
    const unsigned sh = rd16(w + 2);
    return (int)(((w[4 + g / 2] >> (4 * (g % 2))) & 15) | (((sh >> (2 * g)) & 3) << 4)) - 32;
}
/* An IQ4_XS block's 8 integer lanes against a Q8_K block: lane l the sum over the 8 groups of 32 of the group's scale
 * · (levels 4l … 4l+3 times the input's). ggml's AVX2 code (ggml_vec_dot_iq4_xs_q8_K) takes the levels times the
 * input by the sign trick and each lane pair times the scale by madd: the same integers, exact in any order. */
static inline ilanes8 iq4xs_lanes(const uint8_t *w, const uint8_t *x) {
    ilanes8 lane = zero8i();
    for (int g = 0; g < 8; g++)
        lane = ilanes_mla(lane, ilanes32v(iq4_levels(w + 8 + 16 * g), ld32i(x + 4 + 32 * g)), iq4xs_scale(w, g));
    return lane;
}
/* weights IQ4_XS, input Q8_K (ggml_vec_dot_iq4_xs_q8_K, AVX2): per block FMA(d·dy, the block's lane) into ggml's 8
 * float lanes; hsum8 */
static float dot_iq4_xs(const uint8_t *x, const uint8_t *w, int n) {
    lanes8 acc = { 0 };
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += IQ4_XS_BYTES)
        lanes8_fma(&acc, f16s(w) * q8k_d(x), iq4xs_lanes(w, x));
    return lanes8_sum(&acc);
}

/* A Q5_K block's groups 2k (lo) and 2k + 1 (hi), 32 values each; qh: the block's 32 bytes of 5th bits (w + 16) */
static inline void q5k_values(const uint8_t *w, ubytes32 qh, int k, ubytes32 *lo, ubytes32 *hi) {
    const ubytes32 q = ld32u(w + 48 + 32 * k);
    #define LO(r) ((q r & 15) | (((qh r >> (2 * k)) & 1) << 4))
    #define HI(r) ((q r >> 4) | (((qh r >> (2 * k + 1)) & 1) << 4))
    *lo = BYTES32(LO);
    *hi = BYTES32(HI);
    #undef LO
    #undef HI
}
/* One Q5_K block against one Q8_K block: its 8 integer lanes — lane l the sum over the 8 groups of 32 of scale ·
 * (values 4l … 4l+3 of the group, times the input's) — and *imin = Σ min·(the group's input sum), exact. The values
 * are Q4_K's nibbles (group 2k the low ones of qs[32k …], 2k + 1 the high) plus 16 where qh[i]'s bit 2k (2k + 1) is
 * set. AVX2: ggml's own code (ggml_vec_dot_q5_K_q8_K) — Q4_K's scale unpack, the values times the input by maddubs
 * (0..31: no saturation), each lane pair times its group's scale by madd, the mins by one madd and two hadds. */
static inline ilanes8 q5k_block(const uint8_t *w, const uint8_t *x, int *imin) {
#if defined(__AVX2__)
    __m128i prod;
    const __m256i scales = k4_scales_mins(w, x, &prod);
    *imin = _mm_cvtsi128_si32(_mm_hadd_epi32(_mm_hadd_epi32(prod, _mm_setzero_si128()), _mm_setzero_si128()));
    const __m256i m4 = _mm256_set1_epi8(15), one = _mm256_set1_epi8(1);
    const __m256i hb = _mm256_loadu_si256((const __m256i *)(const void *)(w + 16));
    __m256i sumi = _mm256_setzero_si256();
    for (int k = 0; k < 4; k++) {
        const __m256i sl = k4_scale(scales, 2 * k), sh = k4_scale(scales, 2 * k + 1);
        const __m256i q = _mm256_loadu_si256((const __m256i *)(const void *)(w + 48 + 32 * k));
        /* (each byte's bit 2k / 2k + 1 of qh moved to bit 0: a 16-bit shift, then only bit 0 of each byte kept) */
        const __m256i lo = _mm256_add_epi8(_mm256_and_si256(q, m4),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2 * k), one), 4));
        const __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2 * k + 1), one), 4));
        const __m256i pl = _mm256_madd_epi16(sl, _mm256_maddubs_epi16(lo,
                               _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + 64 * k))));
        const __m256i ph = _mm256_madd_epi16(sh, _mm256_maddubs_epi16(hi,
                               _mm256_loadu_si256((const __m256i *)(const void *)(x + 4 + 64 * k + 32))));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
    }
    return (v8i32)sumi;
#else
    int sc[8], mn[8];
    k4_scales(w, sc, mn);
    int m = 0;
    for (int g = 0; g < 8; g++) m += mn[g] * (q8k_bsum(x, 2 * g) + q8k_bsum(x, 2 * g + 1));
    *imin = m;
    const ubytes32 qh = ld32u(w + 16);
    ilanes8 lane = zero8i();
    for (int k = 0; k < 4; k++) {
        ubytes32 lo, hi;
        q5k_values(w, qh, k, &lo, &hi);
        lane = ilanes_mla(lane, ilanes32v(as_i8(lo), ld32i(x + 4 + 64 * k)), sc[2 * k]);
        lane = ilanes_mla(lane, ilanes32v(as_i8(hi), ld32i(x + 4 + 64 * k + 32)), sc[2 * k + 1]);
    }
    return lane;
#endif
}

/* weights Q5_K, input Q8_K (ggml_vec_dot_q5_K_q8_K, AVX2): per block d = dy·d, dmin = −dy·dmin; 8 float lanes, each
 * the block's integer lane (q5k_block) by FMA; the mins as one float, summs = FMA(dmin, (float)imin, summs) — GCC
 * fuses ggml's `summs += dmin * …` there (vfmadd231ss in libggml-cpu); hsum8 of the lanes, plus summs */
static float dot_q5_k(const uint8_t *x, const uint8_t *w, int n) {
    lanes8 acc = { 0 };
    float summs = 0;
    for (int b = 0; b < n / QK_K; b++, x += Q8_K_BYTES, w += Q5_K_BYTES) {
        const float dy = q8k_d(x);
        const float d = dy * f16s(w), dmin = -dy * f16s(w + 2);
        int imin;
        const ilanes8 lane = q5k_block(w, x, &imin);
        summs = FMA(dmin, (float)imin, summs);
        lanes8_fma(&acc, d, lane);
    }
    return lanes8_sum(&acc) + summs;
}

/* xq: rows input rows in the vec_dot type (rows of d_in values); W: d_out weight rows of d_in; bias: d_out or NULL;
 * out: rows * d_out floats. d_in a multiple of the block (32 for Q8_0, Q5_0, Q4_0 and IQ4_NL, 256 for the K-quants and
 * IQ4_XS).
 * LIN_EXPORT(NAME, body) defines the exported nn_linear_NAME; LINEAR_FN(NAME, GRAN, body over j0 … j1) defines
 * lin_NAME and an nn_linear_NAME that hands it to the pool. */
#define LIN_EXPORT(NAME, ...)                                                                                       \
    void nn_linear_##NAME(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias,          \
                          float *out) {                                                                             \
        __VA_ARGS__                                                                                                 \
    }
#define LINEAR_FN(NAME, GRAN, ...)                                                                                  \
    static void lin_##NAME(const struct lin *a, int j0, int j1) {                                                   \
        LIN_UNPACK;                                                                                                 \
        __VA_ARGS__                                                                                                 \
    }                                                                                                               \
    LIN_EXPORT(NAME, LINEAR(lin_##NAME, GRAN))
LINEAR_FN(f32, 1, ROW_LOOP((size_t)d_in * 4, (size_t)d_in * 4, dot_f32))

/* ── tiles (plan 7.4) ─────────────────────────────────────────────────────────────────────────────────────────────
 * A kernel whose outputs are independent dots computes them TILE_RM weight rows × TILE_RN input rows at a time, a
 * tile's accumulators in registers: a weight block loaded (and unpacked) once serves TILE_RN input rows, an input
 * block TILE_RM weight rows, and the tile's chains of multiply-adds run side by side instead of each waiting on its
 * own. The input rows go in blocks of TILE_RB (kept in L2 while the weight tiles pass). A tile changes which outputs
 * are computed together, never an output's own operations, so a tiled kernel gives the bits of the same dot taken
 * one output at a time — llama.cpp's batch kernels (tinyBLAS) tile the same way for the same reason.
 *   TILED_FN(NAME, TILE, XS, WS) defines lin_NAME over tiles (exported by LIN_EXPORT). TILE(x, xs, w, ws, bs,
 * d_in, nm, nr, y, ys, bias) computes nm ≤ TILE_RM weight rows (w, w + ws, …) × nr ≤ TILE_RN input rows (x,
 * x + xs, …) into y[r · ys + m]; TILE_CALL calls it with constant sizes for a full tile and for every shorter run of
 * input rows (a step's one; the 2 or 3 a batch ends with — plan 7.9 (f): with runtime sizes their accumulators lived
 * in memory, a 15-row Q8_0 batch 1.5× ggml's time), which the compiler unrolls into registers; only a tile of fewer
 * weight rows (d_out's last) keeps runtime sizes. XS / WS: bytes per input / weight row (expressions of d_in); bs: the stride of a
 * block of NN_KV_BLOCK values in a weight row that is attention's V (OFF_KV), ignored by a matmul's contiguous rows
 * (OFF_ROW: 0 is passed). Attention's K·q and V·p of a batch are tiles of the same kernel (nn_attention). */
/* the byte offset of value i of a weight row: contiguous (a matmul, K), or V's blocks (nnkern.h) */
_Static_assert(NN_KV_BLOCK % 64 == 0, "a run of 16 values (the tiles) or 64 (the step's V·p lanes) stays in one block");
#define OFF_ROW(i, VW, bs) ((size_t)(i) * (VW))
#define OFF_KV(i, VW, bs)                                                                                           \
    ((size_t)((unsigned)(i) / NN_KV_BLOCK) * (bs) + (size_t)((unsigned)(i) % NN_KV_BLOCK) * (VW))
#if defined(__AVX512F__)
#define TILE_RM 4   /* (16 accumulators + 4 rows of weights + an input of AVX-512's 32 registers) */
#define TILE_RN 4
#else
#define TILE_RM 2   /* (16 floats are 2 of AVX2's 16 registers, 4 of arm64's 32: the same share) */
#define TILE_RN 2
#endif
#ifndef TILE_RB
#define TILE_RB 64
#endif
/* one tile, with constant sizes for TILE_RM weight rows and each count of input rows (1 … TILE_RN) */
#define TILE_CALL(TILE, xr, xs, wj, ws, bs, d_in, nm, nr, y, ys, bj)                                                \
    do {                                                                                                            \
        if ((nm) == TILE_RM && (nr) == TILE_RN) TILE(xr, xs, wj, ws, bs, d_in, TILE_RM, TILE_RN, y, ys, bj);       \
        else if ((nm) == TILE_RM && (nr) == 1) TILE(xr, xs, wj, ws, bs, d_in, TILE_RM, 1, y, ys, bj);               \
        else if (TILE_RN > 2 && (nm) == TILE_RM && (nr) == 2) TILE(xr, xs, wj, ws, bs, d_in, TILE_RM, 2, y, ys, bj); \
        else if (TILE_RN > 3 && (nm) == TILE_RM && (nr) == 3) TILE(xr, xs, wj, ws, bs, d_in, TILE_RM, 3, y, ys, bj); \
        else TILE(xr, xs, wj, ws, bs, d_in, nm, nr, y, ys, bj);                                                     \
    } while (0)
#define TILED_FN(NAME, TILE, XS, WS)                                                                                \
    static void lin_##NAME(const struct lin *a, int j0, int j1) {                                                   \
        LIN_UNPACK;                                                                                                 \
        const size_t xs = (XS), ws = (WS);                                                                          \
        for (int rb = 0; rb < rows; rb += TILE_RB) {                                                                \
            const int re = rb + TILE_RB < rows ? rb + TILE_RB : rows;                                               \
            for (int j = j0; j < j1; j += TILE_RM) {                                                                \
                const int nm = j1 - j < TILE_RM ? j1 - j : TILE_RM;                                                 \
                const uint8_t *wj = (const uint8_t *)W + (size_t)j * ws;                                            \
                const float *bj = bias ? bias + j : NULL;                                                           \
                for (int r = rb; r < re; r += TILE_RN) {                                                            \
                    const int nr = re - r < TILE_RN ? re - r : TILE_RN;                                             \
                    TILE_CALL(TILE, (const uint8_t *)xq + (size_t)r * xs, xs, wj, ws, 0, d_in, nm, nr,              \
                              out + (size_t)r * d_out + j, d_out, bj);                                              \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
    }

/* A batch (two input rows or more) of F32, F16 or BF16 goes through llamafile's tinyBLAS when d_out is a multiple of
 * 4 (ggml_compute_forward_mul_mat → llamafile_sgemm, AVX-512: tinyBLAS<16, __m512, …>): one accumulator of 16 lanes,
 * lane l = fma over values l, l+16, l+32, … in order — the last n mod 16 values one more fma into lanes 0, 1, …
 * (load_partial: the lanes past them multiply zeros, as tinyBLAS's masked load gives) — then reduce16 ("x16"); a full
 * tile of 4 × 4 its 16 reductions at once (reduce16x16). LD16 / LDP: 16 weight values / the first n from bytes, VW
 * bytes a value. The input is floats for every type: F16 / BF16 values widened once a row (nn_quant_f16f / bf16f) —
 * the numbers tinyBLAS widens from halves at every load. y[r · ys + m] gets output (r, m): ys is the output's row
 * stride (a matmul's d_out; attention's own, plan 7.4). X16_BODY(FN, LD16, LDP, VW, OFF) is the tile with weight
 * offsets OFF (16 values never cross a block of V: NN_KV_BLOCK is a multiple of 16): X16_TILE makes a matmul's
 * (x16t_NAME, contiguous) and its lin_NAME, X16_V the tile over V's blocks (x16v_NAME, attention's V·p). Its end reads
 * s only where reduce16x16 filled it (full): filled by a loop in the other branch and read after both, s was "maybe
 * uninitialized" to GCC 13, an error in our checks (build.sh --cflags adds -Werror). */
#if defined(NN_NEON)
#define UNROLL_TILE _Pragma("GCC unroll 4")
#else
#define UNROLL_TILE   /* (the x86 compilers do it without being told) */
#endif
#define X16_BODY(FN, LD16, LDP, VW, OFF)                                                                            \
    static inline __attribute__((always_inline)) void FN(const uint8_t *x, size_t xs, const uint8_t *w, size_t ws,   \
                                                        size_t bs, int d_in, const int nm, const int nr, float *y,  \
                                                        int ys, const float *bias) {                               \
        (void)bs;                                                                                                   \
        lanes16 acc[TILE_RM][TILE_RN];                                                                              \
        /* (every loop over the tile unrolled: one left with an index would keep acc in memory for the others too) */ \
        UNROLL_TILE for (int m = 0; m < TILE_RM; m++)   /* (all of them: GCC 13 can't see that nm bounds the others) */ \
            UNROLL_TILE for (int r = 0; r < TILE_RN; r++) acc[m][r] = splat16(0);                                   \
        int i = 0;                                                                                                  \
        for (; i + 16 <= d_in; i += 16) {                                                                           \
            lanes16 wv[TILE_RM];                                                                                    \
            UNROLL_TILE for (int m = 0; m < nm; m++) wv[m] = LD16(w + (size_t)m * ws + OFF(i, VW, bs));             \
            UNROLL_TILE for (int r = 0; r < nr; r++) {                                                              \
                const lanes16 xv = ld16fb(x + (size_t)r * xs + 4 * (size_t)i);                                      \
                UNROLL_TILE for (int m = 0; m < nm; m++) acc[m][r] = fma16(wv[m], xv, acc[m][r]);                   \
            }                                                                                                       \
        }                                                                                                           \
        if (i < d_in) {                                                                                             \
            lanes16 wv[TILE_RM];                                                                                    \
            UNROLL_TILE for (int m = 0; m < nm; m++) wv[m] = LDP(w + (size_t)m * ws + OFF(i, VW, bs), d_in - i);    \
            UNROLL_TILE for (int r = 0; r < nr; r++) {                                                              \
                const lanes16 xv = ld16f_part(x + (size_t)r * xs + 4 * (size_t)i, d_in - i);                        \
                UNROLL_TILE for (int m = 0; m < nm; m++) acc[m][r] = fma16(wv[m], xv, acc[m][r]);                   \
            }                                                                                                       \
        }                                                                                                           \
        float s[16];                                                                                                \
        const int full = nm * nr == 16;                                                                             \
        if (full) reduce16x16(&acc[0][0], s);                                                                       \
        UNROLL_TILE for (int m = 0; m < nm; m++)                                                                    \
            UNROLL_TILE for (int r = 0; r < nr; r++) {                                                              \
                const float v = full ? s[m * TILE_RN + r] : reduce16v(acc[m][r]);                                   \
                y[(size_t)r * ys + m] = canon(bias ? v + bias[m] : v);                                              \
            }                                                                                                       \
    }
#define X16_TILE(NAME, LD16, LDP, VW)                                                                               \
    X16_BODY(x16t_##NAME, LD16, LDP, VW, OFF_ROW)                                                                   \
    TILED_FN(NAME, x16t_##NAME, (size_t)d_in * 4, (size_t)d_in * (VW))
#define X16_V(NAME, LD16, LDP, VW) X16_BODY(x16v_##NAME, LD16, LDP, VW, OFF_KV)
X16_TILE(f32x16, ld16fb, ld16f_part, 4)
X16_TILE(f16x16, ld16h, ld16h_part, 2)
X16_TILE(bf16x16, ld16b, ld16b_part, 2)
X16_V(f32x16, ld16fb, ld16f_part, 4)
X16_V(f16x16, ld16h, ld16h_part, 2)
LIN_EXPORT(f32x16, LINEAR(lin_f32x16, 1))
LIN_EXPORT(f16x16, LINEAR(lin_f16x16, 1))
LIN_EXPORT(bf16x16, LINEAR(lin_bf16x16, 1))
/* (each chunk converts the input row once by ROW, then DOTF takes the floats; a row too long for the stack: DOTH) */
#define HALF_LOOP(ROW, DOTF, DOTH)                                                                                  \
    float buf[F16_STACK];                                                                                           \
    for (int r = 0; r < rows; r++) {                                                                                \
        const uint8_t *xr = (const uint8_t *)xq + (size_t)r * d_in * 2;                                             \
        const float *xf = ROW(xr, d_in, buf);                                                                       \
        float *y = out + (size_t)r * d_out;                                                                         \
        for (int j = j0; j < j1; j++) {                                                                             \
            const uint8_t *wr = (const uint8_t *)W + (size_t)j * d_in * 2;                                          \
            const float s = xf ? DOTF(xf, wr, d_in) : DOTH(xr, wr, d_in);                                           \
            y[j] = canon(bias ? s + bias[j] : s);                                                                   \
        }                                                                                                           \
    }
LINEAR_FN(f16, 1, HALF_LOOP(f16_row, dot_hf, dot_f16h))
LINEAR_FN(bf16, 1, HALF_LOOP(bf16_row, dot_bxf, dot_bf16))
/* Weights Q8_0, Q5_0, Q4_0 or IQ4_NL (not repacked), input Q8_0 (ggml_vec_dot_q8_0_q8_0 / _q5_0_q8_0 / _q4_0_q8_0,
 * AVX2; a batch through tinyBLAS_Q0_AVX gives each output the same; IQ4_NL's vec_dot does not — its one row is
 * dot_iq4_nl, below), one row or a batch: per block d = dw · dx; 8 float lanes, lane l += d · (the integer sum of
 * values 4l … 4l+3) by FMA; hsum8. VALS(wb): a weight block's 32 values (Q5_0's value j: j < 16 qs[j]'s low nibble,
 * else qs[j − 16]'s high nibble, its 5th bit qh's bit j, minus 16; Q4_0's the same nibbles minus 8; IQ4_NL's their
 * levels). In tiles
 * (above): a weight block is unpacked once for TILE_RN input rows. (A batch of OP_LANES rows or more: the outer
 * product, below.) */
#define Q8_TILE(NAME, WBYTES, VALS)                                                                                 \
    static inline __attribute__((always_inline)) void q8t_##NAME(const uint8_t *x, size_t xs, const uint8_t *w,     \
                                                                size_t ws, size_t bs, int d_in, const int nm,       \
                                                                const int nr, float *y, int d_out,                  \
                                                                const float *bias) {                                \
        (void)bs;                                                                                                   \
        lanes8 acc[TILE_RM][TILE_RN];                                                                               \
        for (int m = 0; m < nm; m++) for (int r = 0; r < nr; r++) acc[m][r] = (lanes8){ 0 };                        \
        for (int b = 0; b < d_in / QK8_0; b++) {                                                                    \
            bytes32 wv[TILE_RM];                                                                                    \
            float dw[TILE_RM];                                                                                      \
            for (int m = 0; m < nm; m++) {                                                                          \
                const uint8_t *wb = w + (size_t)m * ws + (size_t)b * (WBYTES);                                      \
                wv[m] = VALS(wb);                                                                                   \
                dw[m] = f16s(wb);                                                                                   \
            }                                                                                                       \
            /* (unrolled, so that acc[m][r] is a register, not a stack slot each block loads and stores) */         \
            _Pragma("GCC unroll 4") for (int r = 0; r < nr; r++) {                                                  \
                const uint8_t *xb = x + (size_t)r * xs + (size_t)b * Q8_0_BYTES;                                    \
                const bytes32 xv = ld32i(xb + 2);                                                                   \
                const float dx = f16s(xb);                                                                          \
                _Pragma("GCC unroll 4") for (int m = 0; m < nm; m++)                                                \
                    lanes8_fma(&acc[m][r], dw[m] * dx, ilanes32v(wv[m], xv));                                       \
            }                                                                                                       \
        }                                                                                                           \
        for (int m = 0; m < nm; m++)                                                                                \
            for (int r = 0; r < nr; r++) {                                                                          \
                const float s = lanes8_sum(&acc[m][r]);                                                             \
                y[(size_t)r * d_out + m] = canon(bias ? s + bias[m] : s);                                           \
            }                                                                                                       \
    }                                                                                                               \
    TILED_FN(NAME, q8t_##NAME, (size_t)(d_in / QK8_0) * Q8_0_BYTES, (size_t)(d_in / QK8_0) * (WBYTES))
Q8_TILE(q8_0, Q8_0_BYTES, q8_0_values)
Q8_TILE(q5_0, Q5_0_BYTES, q5_0_values)
Q8_TILE(iq4_nl, IQ4_NL_BYTES, iq4_nl_values)
Q8_TILE(q4_0, Q4_0_BYTES, q4_0_values)
/* One input row (a generation step): weight rows one at a time, the input's block scales made floats once — the same
 * operations per output as the tile, measured faster than a tile of TILE_RM weight rows over one input row (plan 7.4:
 * SmolLM2-135M Q8_0's step matmuls, one thread, 13.1 ms against 15.7–19.5). Up to Q8_ROW_MAX blocks (d_in ≤
 * F16_STACK); a longer row goes to the tile. q8r_NAME(x, nb, w, ws, n, y, bias): n weight rows of nb blocks from w,
 * ws bytes apart — a matmul's, or the positions of a Q8_0 K cache (nn_attention). */
#define Q8_ROW_MAX (F16_STACK / QK8_0)
#define Q8_ROW(NAME, WBYTES, VALS)                                                                                  \
    static inline __attribute__((always_inline)) void q8r_##NAME(const uint8_t *x, int nb, const uint8_t *w,        \
                                                                size_t ws, int n, float *y, const float *bias) {    \
        float xd[Q8_ROW_MAX];                                                                                       \
        for (int b = 0; b < nb; b++) xd[b] = f16s(x + (size_t)b * Q8_0_BYTES);                                     \
        for (int j = 0; j < n; j++) {                                                                               \
            const uint8_t *wj = w + (size_t)j * ws;                                                                 \
            lanes8 acc = { 0 };                                                                                     \
            for (int b = 0; b < nb; b++) {                                                                          \
                const uint8_t *wb = wj + (size_t)b * (WBYTES);                                                      \
                lanes8_fma(&acc, f16s(wb) * xd[b], ilanes32v(VALS(wb), ld32i(x + (size_t)b * Q8_0_BYTES + 2)));     \
            }                                                                                                       \
            const float s = lanes8_sum(&acc);                                                                       \
            y[j] = canon(bias ? s + bias[j] : s);                                                                   \
        }                                                                                                           \
    }                                                                                                               \
    static void lin_##NAME##r(const struct lin *a, int j0, int j1) {                                                \
        LIN_UNPACK;                                                                                                 \
        (void)d_out;                                                                                                \
        const int nb = d_in / QK8_0;                                                                                \
        const size_t ws = (size_t)nb * (WBYTES);                                                                    \
        q8r_##NAME((const uint8_t *)xq, nb, (const uint8_t *)W + (size_t)j0 * ws, ws, j1 - j0, out + j0,           \
                   bias ? bias + j0 : NULL);                                                                        \
    }
Q8_ROW(q8_0, Q8_0_BYTES, q8_0_values)
Q8_ROW(q5_0, Q5_0_BYTES, q5_0_values)
Q8_ROW(q4_0, Q4_0_BYTES, q4_0_values)
/* One input row of IQ4_NL (not repacked) is not tinyBLAS's: llamafile_sgemm declines a batch of fewer than 2 rows,
 * and llama.cpp runs ggml_vec_dot_iq4_nl_q8_0 (its AVX2 code, also in the AVX-512 build) — blocks in pairs, the even
 * block's 8 lanes FMA'd into one accumulator and the odd one's into another, hsum_float_8 of their lane sums; an odd
 * last block after them in scalar, sum = FMA((float)its integer, dy·dx, sum) (fused by GCC in ggml's build). */
static float dot_iq4_nl(const uint8_t *x, const uint8_t *w, int n) {
    const int nb = n / QK8_0;
    lanes8 a1 = { 0 }, a2 = { 0 };
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *w0 = w + (size_t)b * IQ4_NL_BYTES, *w1 = w0 + IQ4_NL_BYTES;
        const uint8_t *x0 = x + (size_t)b * Q8_0_BYTES, *x1 = x0 + Q8_0_BYTES;
        lanes8_fma(&a1, f16s(x0) * f16s(w0), ilanes32v(iq4_nl_values(w0), ld32i(x0 + 2)));
        lanes8_fma(&a2, f16s(x1) * f16s(w1), ilanes32v(iq4_nl_values(w1), ld32i(x1 + 2)));
    }
    const lanes8 s = lanes8_add(a1, a2);
    float sum = lanes8_sum(&s);
    if (b < nb) {
        const uint8_t *wb = w + (size_t)b * IQ4_NL_BYTES, *xb = x + (size_t)b * Q8_0_BYTES;
        sum = FMA((float)ilanes_sum(ilanes32v(iq4_nl_values(wb), ld32i(xb + 2))), f16s(xb) * f16s(wb), sum);
    }
    return sum;
}
static void lin_iq4_nlr(const struct lin *a, int j0, int j1) {
    LIN_UNPACK;
    ROW_LOOP((size_t)(d_in / QK8_0) * Q8_0_BYTES, (size_t)(d_in / QK8_0) * IQ4_NL_BYTES, dot_iq4_nl)
}
LINEAR_FN(q2_k, 1, ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q2_K_BYTES, dot_q2_k))
LINEAR_FN(q3_k, 1, ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q3_K_BYTES, dot_q3_k))
LINEAR_FN(q4_k, 1, ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q4_K_BYTES, dot_q4_k))
LINEAR_FN(q5_k, 1, ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q5_K_BYTES, dot_q5_k))
LINEAR_FN(q6_k, 1, ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * Q6_K_BYTES, dot_q6_k))
LINEAR_FN(iq4_xs, 1, ROW_LOOP((size_t)(d_in / QK_K) * Q8_K_BYTES, (size_t)(d_in / QK_K) * IQ4_XS_BYTES, dot_iq4_xs))

/* ── batches as an outer product (plan 7.4) ───────────────────────────────────────────────────────────────────────
 * A batch of Q2_K … Q6_K or IQ4_XS — eight input rows or more, through ggml's tiled matmul ("q2_kt" … "q6_kt",
 * "iq4_xst"), or a repacked Q2_K's / Q4_K's gemm rows ("q2_kx8", "q4_kx8") — and a batch of Q8_0, Q5_0, Q4_0 or IQ4_NL
 * (the last two also repacked: "q4_0x8", "iq4_nlx8") of OP_LANES input rows or more computes OP_LANES weight rows at
 * once, one a lane. Their blocks are unpacked once (kt_prep_*, q0_prep_*: the values transposed — 4 of a row
 * side by side, a step 64 bytes — and the scales a lane each), a chunk of blocks at a time, for every input row of a
 * run of OP_RB. Then per input row and block: 4 input values at a time against the 16 rows (dp4u / dp4s: each lane's
 * 4 products), the exact integers ggml sums — grouped by weight row instead of by lane: exact in any order — and each
 * lane's float operations, the ones llama.cpp's kernel does for that output:
 *   q2_kt … q6_kt (ggml-cpu/tiled: ggml_compute_forward_mul_mat_tiled, AVX-512 VNNI microkernel; the input
 *     Q8_K): s1 = Σ scale·(dot − BIAS·sum), for Q2_K / Q4_K / Q5_K s2 = Σ min·sum, over its groups (Q4_K / Q5_K: 8
 *     of 32, BIAS 0 — Q5_K the same kernel as Q4_K, its values 0..31; Q2_K: 16 of 16, BIAS 0; Q6_K: 16 of 16,
 *     BIAS 32 — its values taken 0..63, the −32 from the input's sums of 16; Q3_K: Q6_K's kernel with BIAS 4, its
 *     values taken 0..7, its scales the 6 bits − 32); r = (float)s1·d; with mins r = FMA(−dmin, (float)s2, r)
 *     (fnmadd); acc = FMA(r, dy, acc) (a product and a sum, which GCC fuses)
 *   q4_kx8's gemm (ggml_gemm_q4_K_8x8_q8_K, per = 2, above): per pair of groups k, acc = FMA(isum_k, d·dy, acc),
 *     accm = FMA(imin_k, dmin·dy, accm); the value acc − accm. q2_kx8's (ggml_gemm_q2_K_8x8_q8_K, AVX-512): the
 *     same per half block (8 groups of 16)
 *   Q8_0, Q5_0 (as Q8_TILE: ggml's 8 lanes of an output, lane k the values 4k … 4k+3 of each block): 8 accumulators,
 *     acc_k = FMA(isum_k, dw·dx, acc_k); the value hsum8's additions (lanes8_sum)
 * A tile of fewer rows (d_out's last) unpacks zeros for the others and stores its own. Unpacking a tile costs about
 * what ten input rows' products do, so the run is long (OP_RB 128: a chunk's input, ≤ 300 KB, stays in L2) and Q8_0 /
 * Q5_0 take it from OP_LANES rows — a tile then serves at least as many input rows as it holds weight rows (measured,
 * 960 × 2560: the row tiles win below 10–12 rows, this from 12–16); fewer rows stay in Q8_TILE, the same bits. */
#define OP_LANES 16
#define OP_RB 128
#define KT_CHUNK 8
#define Q0_CHUNK 32
struct kt_prep {
    uint8_t q[KT_CHUNK][QK_K / 4][OP_LANES][4];   /* [block][step][row]: values 4·step … 4·step + 3 of the row */
    int32_t sc[KT_CHUNK][16][OP_LANES];             /* group scales (Q4_K / Q5_K: 8 groups, the others 16) */
    int32_t mn[KT_CHUNK][16][OP_LANES];             /* group mins (Q2_K: 16, Q4_K / Q5_K: 8) */
    float d[KT_CHUNK][OP_LANES], dmin[KT_CHUNK][OP_LANES];
};
struct q0_prep {
    uint8_t q[Q0_CHUNK][QK8_0 / 4][OP_LANES][4];  /* [block][step][row]: values 4·step … 4·step + 3 (int8) */
    int32_t sw[Q0_CHUNK][QK8_0 / 4][OP_LANES];    /* −128 × their sum (dp4s's VNNI form; Q0_BIAS) */
    float d[Q0_CHUNK][OP_LANES];
};
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; }
#if defined(NN_NEON)
/* acc + for each of 16 lanes the 4 products of its weight bytes w64[4l … 4l+3] (int8) with x4's 4 bytes (int8) */
static inline ilanes16 dp4_neon(ilanes16 acc, const uint8_t *w64, uint32_t x4) {
    const int8x16_t x = vreinterpretq_s8_u32(vdupq_n_u32(x4));
    const int8_t *w = (const int8_t *)w64;
    return (ilanes16){ sdot4(acc.a, vld1q_s8(w), x), sdot4(acc.b, vld1q_s8(w + 16), x),
                       sdot4(acc.c, vld1q_s8(w + 32), x), sdot4(acc.d, vld1q_s8(w + 48), x) };
}
#endif
/* dp4u: acc + for each lane l the 4 products of its weight bytes w64[4l … 4l+3] (0..63) with x4's 4 input bytes
 * (int8). AVX-512 VNNI's vpdpbusd (the weights unsigned, the input signed); AVX-VNNI's on halves; AVX2: maddubs then
 * madd (a pair at most 2·63·128 in size: no saturation); else lane by lane. */
static inline ilanes16 dp4u(ilanes16 acc, const uint8_t *w64, uint32_t x4) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    return (v16i32)_mm512_dpbusd_epi32((__m512i)acc, _mm512_loadu_si512(w64), _mm512_set1_epi32((int)x4));
#elif defined(__AVX2__)
    const __m256i xb = _mm256_set1_epi32((int)x4);
    __m256i h[2];
    __builtin_memcpy(h, &acc, 64);
    for (int i = 0; i < 2; i++) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)(const void *)(w64 + 32 * i));
#if defined(__AVXVNNI__)
        h[i] = _mm256_dpbusd_avx_epi32(h[i], wv, xb);
#else
        h[i] = _mm256_add_epi32(h[i], _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xb), _mm256_set1_epi16(1)));
#endif
    }
    __builtin_memcpy(&acc, h, 64);
    return acc;
#elif defined(NN_NEON)
    return dp4_neon(acc, w64, x4);   /* (weights 0..63: the same values read as int8) */
#else
    v16u32 w;
    __builtin_memcpy(&w, w64, 64);
    for (int e = 0; e < 4; e++) acc += (v16i32)((w >> (8 * e)) & 255u) * (int32_t)(int8_t)(x4 >> (8 * e));
    return acc;
#endif
}
/* dp4ss: acc + for each lane l the 4 products of its weight bytes w64[4l … 4l+3] (int8, never −128: IQ4's levels)
 * with x4's 4 input bytes (int8, never −128), by ggml's sign trick — |w| unsigned times x carrying w's sign: AVX-512
 * VNNI's vpdpbusd (the sign by a masked negation: AVX-512 has no vpsignb), AVX-VNNI's on halves, AVX2 maddubs (a pair
 * at most 2·127·127: no saturation) then madd; NEON's signed dot; else lane by lane (each byte sign-extended by
 * shifts: the unsigned one left, the signed one right). Exact everywhere. (dp4u would saturate or misread levels past
 * 127 if they were biased to unsigned, as ggml's tiled kernel notes for iq4_xs.) */
static inline ilanes16 dp4ss(ilanes16 acc, const uint8_t *w64, uint32_t x4) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i w = _mm512_loadu_si512(w64), x = _mm512_set1_epi32((int)x4);
    const __m512i sx = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(w), _mm512_setzero_si512(), x);
    return (v16i32)_mm512_dpbusd_epi32((__m512i)acc, _mm512_abs_epi8(w), sx);
#elif defined(__AVX2__)
    const __m256i xb = _mm256_set1_epi32((int)x4);
    __m256i h[2];
    __builtin_memcpy(h, &acc, 64);
    for (int i = 0; i < 2; i++) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)(const void *)(w64 + 32 * i));
        const __m256i aw = _mm256_sign_epi8(wv, wv), sx = _mm256_sign_epi8(xb, wv);
#if defined(__AVXVNNI__)
        h[i] = _mm256_dpbusd_avx_epi32(h[i], aw, sx);
#else
        h[i] = _mm256_add_epi32(h[i], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), _mm256_set1_epi16(1)));
#endif
    }
    __builtin_memcpy(&acc, h, 64);
    return acc;
#elif defined(NN_NEON)
    return dp4_neon(acc, w64, x4);
#else
    v16u32 w;
    __builtin_memcpy(&w, w64, 64);
    for (int e = 0; e < 4; e++)
        acc += ((v16i32)(w << (24 - 8 * e)) >> 24) * (int32_t)(int8_t)(x4 >> (8 * e));
    return acc;
#endif
}
/* dp4s: for each lane l the 4 products of its weight bytes w64[4l … 4l+3] (int8) with x4's 4 input bytes (int8, a
 * Q8_0 input: never −128), summed. With VNNI (Q0_BIAS): vpdpbusd on x + 128 (unsigned) and the weights (signed),
 * started at sw = −128·Σw (the prep's); AVX2: ggml's sign trick — |w| by maddubs with x carrying w's sign (a pair
 * at most 2·128·127: no saturation), then madd; else lane by lane. */
#if (defined(__AVX512VNNI__) && defined(__AVX512F__)) || defined(__AVXVNNI__)
#define Q0_BIAS 1
#else
#define Q0_BIAS 0
#endif
static inline ilanes16 dp4s(const int32_t *sw, const uint8_t *w64, uint32_t x4) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    return (v16i32)_mm512_dpbusd_epi32(_mm512_loadu_si512(sw), _mm512_set1_epi32((int)(x4 ^ 0x80808080u)),
                                       _mm512_loadu_si512(w64));
#elif defined(__AVX2__)
    ilanes16 acc;
    __m256i h[2];
#if defined(__AVXVNNI__)
    const __m256i xb = _mm256_set1_epi32((int)(x4 ^ 0x80808080u));
    for (int i = 0; i < 2; i++)
        h[i] = _mm256_dpbusd_avx_epi32(_mm256_loadu_si256((const __m256i *)(const void *)(sw + 8 * i)), xb,
                                       _mm256_loadu_si256((const __m256i *)(const void *)(w64 + 32 * i)));
#else
    (void)sw;
    const __m256i xb = _mm256_set1_epi32((int)x4);
    for (int i = 0; i < 2; i++) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)(const void *)(w64 + 32 * i));
        h[i] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xb, wv)),
                                 _mm256_set1_epi16(1));
    }
#endif
    __builtin_memcpy(&acc, h, 64);
    return acc;
#elif defined(NN_NEON)
    (void)sw;
    return dp4_neon(splat16i(0), w64, x4);
#else
    (void)sw;
    v16u32 w;
    __builtin_memcpy(&w, w64, 64);
    v16i32 acc = { 0 };
    for (int e = 0; e < 4; e++)
        acc += ((v16i32)(w << (24 - 8 * e)) >> 24) * (int32_t)(int8_t)(x4 >> (8 * e));
    return acc;
#endif
}
/* acc + dp4s */
static inline ilanes16 dp4s_add(ilanes16 acc, const int32_t *sw, const uint8_t *w64, uint32_t x4) {
#if defined(NN_NEON)
    (void)sw;
    return dp4_neon(acc, w64, x4);
#else
    return add16i(acc, dp4s(sw, w64, x4));
#endif
}
/* a row's 256 values (one byte each) into the tile, row m of block b */
static inline void kt_put(struct kt_prep *P, int b, int m, const uint8_t *v) {
    for (int k = 0; k < QK_K / 4; k++) __builtin_memcpy(P->q[b][k][m], v + 4 * k, 4);
}
/* KT_PREP(NAME, WBYTES, DOFF, body): kt_prep_NAME unpacks nm rows (w, w + ws, …) of c blocks of WBYTES bytes, w at the
 * first of them. The body, for block wb of row m: the 256 values into v (32 bytes a run), the scales into P->sc[b][g][m]
 * and, of the types with mins, P->mn[b][g][m] and P->dmin[b][m]; d is the fp16 at DOFF. */
#define KT_PREP(NAME, WBYTES, DOFF, ...)                                                                            \
    static void kt_prep_##NAME(const uint8_t *w, size_t ws, int nm, int c, struct kt_prep *P) {                     \
        if (nm < OP_LANES) __builtin_memset(P, 0, sizeof *P);                                                       \
        for (int b = 0; b < c; b++)                                                                                 \
            for (int m = 0; m < nm; m++) {                                                                          \
                const uint8_t *wb = w + (size_t)m * ws + (size_t)b * (WBYTES);                                      \
                ubytes32 v[QK_K / 32];                                                                              \
                __VA_ARGS__                                                                                         \
                kt_put(P, b, m, (const uint8_t *)v);                                                                \
                P->d[b][m] = f16s(wb + (DOFF));                                                                     \
            }                                                                                                       \
    }
KT_PREP(q4_k, Q4_K_BYTES, 0,
    for (int k = 0; k < 4; k++) {   /* (group 2k the low nibbles of 32 bytes, 2k + 1 the high) */
        q4k_values(wb, k, &v[2 * k], &v[2 * k + 1]);
    }
    for (int g = 0; g < 8; g++) scale_min_k4(g, wb + 4, &P->sc[b][g][m], &P->mn[b][g][m]);
    P->dmin[b][m] = f16s(wb + 2);)
KT_PREP(q5_k, Q5_K_BYTES, 0,
    const ubytes32 qh = ld32u(wb + 16);
    for (int k = 0; k < 4; k++) q5k_values(wb, qh, k, &v[2 * k], &v[2 * k + 1]);
    for (int g = 0; g < 8; g++) scale_min_k4(g, wb + 4, &P->sc[b][g][m], &P->mn[b][g][m]);
    P->dmin[b][m] = f16s(wb + 2);)
KT_PREP(q6_k, Q6_K_BYTES, 208,
    for (int h = 0; h < 2; h++) q6k_values(wb, h, v + 4 * h);
    for (int g = 0; g < 16; g++) P->sc[b][g][m] = (int8_t)wb[192 + g];)
KT_PREP(q2_k, Q2_K_BYTES, 80,
    for (int h = 0; h < 2; h++) q2k_values(wb, h, v + 4 * h);
    for (int g = 0; g < 16; g++) {
        P->sc[b][g][m] = wb[g] & 15;
        P->mn[b][g][m] = wb[g] >> 4;
    }
    P->dmin[b][m] = f16s(wb + 82);)
KT_PREP(q3_k, Q3_K_BYTES, 108,
    for (int h = 0; h < 2; h++) q3k_values(wb, h, v + 4 * h);
    int8_t sc[16];
    q3k_scales(wb, sc);
    for (int g = 0; g < 16; g++) P->sc[b][g][m] = sc[g];)
/* IQ4_XS: the levels kept signed (int8's bytes, read by dp4ss), the 8 scales ls − 32 */
KT_PREP(iq4_xs, IQ4_XS_BYTES, 0,
    for (int g = 0; g < 8; g++) {
        const bytes32 l = iq4_levels(wb + 8 + 16 * g);
        __builtin_memcpy(&v[g], &l, 32);
        P->sc[b][g][m] = iq4xs_scale(wb, g);
    })
/* Q8_0 / Q5_0 (VALS: a block's 32 values as int8); with Q0_BIAS also each step's −128·Σw, from the transposed bytes
 * (each lane's 4 bytes sign-extended by shifts: the unsigned shift left, the signed one right) */
#define Q0_PREP(NAME, WBYTES, VALS)                                                                                 \
    static void q0_prep_##NAME(const uint8_t *w, size_t ws, int nm, int c, struct q0_prep *P) {                     \
        if (nm < OP_LANES) __builtin_memset(P, 0, sizeof *P);                                                       \
        for (int b = 0; b < c; b++)                                                                                 \
            for (int m = 0; m < nm; m++) {                                                                          \
                const uint8_t *wb = w + (size_t)m * ws + (size_t)b * (WBYTES);                                      \
                const bytes32 v = VALS(wb);                                                                         \
                uint8_t vb[QK8_0];                                                                                  \
                __builtin_memcpy(vb, &v, QK8_0);                                                                    \
                for (int k = 0; k < QK8_0 / 4; k++) __builtin_memcpy(P->q[b][k][m], vb + 4 * k, 4);                 \
                P->d[b][m] = f16s(wb);                                                                              \
            }                                                                                                       \
        if (Q0_BIAS)                                                                                                \
            for (int b = 0; b < c; b++)                                                                             \
                for (int k = 0; k < QK8_0 / 4; k++) {                                                               \
                    v16u32 u;                                                                                       \
                    __builtin_memcpy(&u, P->q[b][k], 64);                                                           \
                    const v16i32 s = ((v16i32)(u << 24) >> 24) + ((v16i32)(u << 16) >> 24) +                        \
                                     ((v16i32)(u << 8) >> 24) + ((v16i32)u >> 24);                                  \
                    const v16i32 sw = s * -128;                                                                     \
                    __builtin_memcpy(P->sw[b][k], &sw, 64);                                                         \
                }                                                                                                   \
    }
Q0_PREP(q8_0, Q8_0_BYTES, q8_0_values)
Q0_PREP(q5_0, Q5_0_BYTES, q5_0_values)
Q0_PREP(iq4_nl, IQ4_NL_BYTES, iq4_nl_values)
Q0_PREP(q4_0, Q4_0_BYTES, q4_0_values)
/* group g's dot for the 16 rows against input block xb, in groups of 4·N4 values (N4 8: Q4_K's / Q5_K's 32, 4:
 * Q2_K's 16); kt_gsum the input's sum over that group (Q8_K's sums are of 16) */
static inline ilanes16 kt_group(const struct kt_prep *P, int b, int g, int n4, const uint8_t *xb) {
    ilanes16 ag = splat16i(0);
    for (int k = n4 * g; k < n4 * g + n4; k++) ag = dp4u(ag, P->q[b][k][0], rd32(xb + 4 + 4 * k));
    return ag;
}
static inline int kt_gsum(const uint8_t *xb, int g, int n4) {
    return n4 == 4 ? q8k_bsum(xb, g) : q8k_bsum(xb, 2 * g) + q8k_bsum(xb, 2 * g + 1);
}
/* OP_FN(NAME, BLOCK, XBYTES, WBYTES, PREP_T, PREP, CHUNK, NACC, VALUE, body): op_NAME(a, j0, j1, r1) for weight
 * rows j0 … j1 − 1 and input rows 0 … r1 − 1. BLOCK values a block, XBYTES / WBYTES an input / weight block's bytes;
 * PREP unpacks CHUNK blocks of a tile into P (a PREP_T); the body updates the lanes' NACC accumulators acc[] for
 * input block xb, block b of the chunk; VALUE the lanes' outputs from the accumulators A[]. OP_CHUNK_FN: the same, its
 * body for the chunk's c blocks at once, the input's from xr. */
#define OP_FN(NAME, BLOCK, XBYTES, WBYTES, PREP_T, PREP, CHUNK, NACC, VALUE, ...)                                   \
    OP_CHUNK_FN(NAME, BLOCK, XBYTES, WBYTES, PREP_T, PREP, CHUNK, NACC, VALUE,                                      \
        for (int b = 0; b < c; b++) {                                                                               \
            const uint8_t *xb = xr + (size_t)b * (XBYTES);                                                          \
            __VA_ARGS__                                                                                             \
        })
#define OP_CHUNK_FN(NAME, BLOCK, XBYTES, WBYTES, PREP_T, PREP, CHUNK, NACC, VALUE, ...)                             \
    static void op_##NAME(const struct lin *a, int j0, int j1, int r1) {                                            \
        LIN_UNPACK;                                                                                                 \
        const int nb = d_in / (BLOCK);                                                                              \
        const size_t xs = (size_t)nb * (XBYTES), ws = (size_t)nb * (WBYTES);                                        \
        PREP_T P;                                                                                                   \
        lanes16 accs[OP_RB][NACC];                                                                                  \
        for (int rb = 0; rb < r1; rb += OP_RB) {                                                                    \
            const int re = rb + OP_RB < r1 ? rb + OP_RB : r1;                                                       \
            for (int j = j0; j < j1; j += OP_LANES) {                                                               \
                const int nm = j1 - j < OP_LANES ? j1 - j : OP_LANES;                                               \
                for (int r = 0; r < re - rb; r++)                                                                   \
                    for (int i = 0; i < (NACC); i++) accs[r][i] = splat16(0);                                       \
                for (int b0 = 0; b0 < nb; b0 += (CHUNK)) {                                                          \
                    const int c = nb - b0 < (CHUNK) ? nb - b0 : (CHUNK);                                            \
                    PREP((const uint8_t *)W + (size_t)j * ws + (size_t)b0 * (WBYTES), ws, nm, c, &P);               \
                    for (int r = rb; r < re; r++) {                                                                 \
                        lanes16 acc[NACC];                                                                          \
                        for (int i = 0; i < (NACC); i++) acc[i] = accs[r - rb][i];                                  \
                        const uint8_t *xr = (const uint8_t *)xq + (size_t)r * xs + (size_t)b0 * (XBYTES);           \
                        __VA_ARGS__                                                                                 \
                        for (int i = 0; i < (NACC); i++) accs[r - rb][i] = acc[i];                                  \
                    }                                                                                               \
                }                                                                                                   \
                for (int r = rb; r < re; r++) {                                                                     \
                    const lanes16 *A = accs[r - rb];                                                                \
                    const lanes16 v = VALUE;                                                                        \
                    for (int m = 0; m < nm; m++)                                                                    \
                        out[(size_t)r * d_out + j + m] = canon(bias ? lane16(&v, m) + bias[j + m] : lane16(&v, m)); \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
    }
/* the tiled body of the types with scales and mins, groups of 4·N4 values (one kernel in ggml-cpu/tiled: Q4_K and
 * Q5_K 8 groups of 32, N4 8; Q2_K 16 of 16, N4 4) */
#define KT_SCMIN_BODY(N4)                                                                                           \
    ilanes16 s1 = splat16i(0), s2 = s1;                                                                             \
    for (int g = 0; g < QK_K / 4 / (N4); g++) {                                                                     \
        s1 = mla16i(kt_group(&P, b, g, (N4), xb), ld16i(P.sc[b][g]), s1);                                           \
        s2 = mla16in(ld16i(P.mn[b][g]), kt_gsum(xb, g, (N4)), s2);                                                  \
    }                                                                                                               \
    lanes16 rr = mul16(cvt16(s1), ld16f(P.d[b]));                                                                   \
    rr = fma16(neg16(ld16f(P.dmin[b])), cvt16(s2), rr);                                                             \
    acc[0] = fma16(rr, splat16(q8k_d(xb)), acc[0]);
OP_FN(q2_kt, QK_K, Q8_K_BYTES, Q2_K_BYTES, struct kt_prep, kt_prep_q2_k, KT_CHUNK, 1, A[0], KT_SCMIN_BODY(4))
OP_FN(q4_kt, QK_K, Q8_K_BYTES, Q4_K_BYTES, struct kt_prep, kt_prep_q4_k, KT_CHUNK, 1, A[0], KT_SCMIN_BODY(8))
OP_FN(q5_kt, QK_K, Q8_K_BYTES, Q5_K_BYTES, struct kt_prep, kt_prep_q5_k, KT_CHUNK, 1, A[0], KT_SCMIN_BODY(8))
/* the tiled body of the types with signed scales and no mins (one kernel in ggml-cpu/tiled: Q6_K and Q3_K, 16 groups
 * of 16, the values taken unsigned (dp4u) and BIAS times the input's sums of 16 subtracted; IQ4_XS, 8 groups of 32,
 * its levels signed (dp4ss), BIAS 0 — ggml biases them by 128 and subtracts 128·the sums: the same integers) */
#define KT_BIAS_BODY(BIAS, N4, DP)                                                                                  \
    ilanes16 s1 = splat16i(0);                                                                                      \
    for (int g = 0; g < QK_K / 4 / (N4); g++) {                                                                     \
        ilanes16 ag = splat16i(-(BIAS) * kt_gsum(xb, g, (N4)));                                                     \
        for (int k = (N4) * g; k < (N4) * g + (N4); k++) ag = DP(ag, P.q[b][k][0], rd32(xb + 4 + 4 * k));           \
        s1 = mla16i(ag, ld16i(P.sc[b][g]), s1);                                                                     \
    }                                                                                                               \
    const lanes16 rr = mul16(cvt16(s1), ld16f(P.d[b]));                                                             \
    acc[0] = fma16(rr, splat16(q8k_d(xb)), acc[0]);
OP_FN(q3_kt, QK_K, Q8_K_BYTES, Q3_K_BYTES, struct kt_prep, kt_prep_q3_k, KT_CHUNK, 1, A[0], KT_BIAS_BODY(4, 4, dp4u))
OP_FN(q6_kt, QK_K, Q8_K_BYTES, Q6_K_BYTES, struct kt_prep, kt_prep_q6_k, KT_CHUNK, 1, A[0], KT_BIAS_BODY(32, 4, dp4u))
OP_FN(iq4_xst, QK_K, Q8_K_BYTES, IQ4_XS_BYTES, struct kt_prep, kt_prep_iq4_xs, KT_CHUNK, 1, A[0],
      KT_BIAS_BODY(0, 8, dp4ss))
/* a repacked gemm's body (groups of 4·N4 values, PER groups to one FMA pair: Q4_K 2 of 32, Q2_K 8 of 16) */
#define KX8_BODY(N4, PER)                                                                                           \
    const float dy = q8k_d(xb);                                                                                     \
    const lanes16 dd = scale16(ld16f(P.d[b]), dy), dm = scale16(ld16f(P.dmin[b]), dy);                              \
    for (int k = 0; k < QK_K / 4 / (N4); k += (PER)) {                                                              \
        ilanes16 pk = splat16i(0), mk = pk;                                                                         \
        for (int g = k; g < k + (PER); g++) {                                                                       \
            pk = mla16i(kt_group(&P, b, g, (N4), xb), ld16i(P.sc[b][g]), pk);                                       \
            mk = mla16in(ld16i(P.mn[b][g]), kt_gsum(xb, g, (N4)), mk);                                              \
        }                                                                                                           \
        acc[0] = fma16(cvt16(pk), dd, acc[0]);                                                                      \
        acc[1] = fma16(cvt16(mk), dm, acc[1]);                                                                      \
    }
OP_FN(q2_kx8g, QK_K, Q8_K_BYTES, Q2_K_BYTES, struct kt_prep, kt_prep_q2_k, KT_CHUNK, 2, sub16(A[0], A[1]), KX8_BODY(4, 8))
OP_FN(q4_kx8g, QK_K, Q8_K_BYTES, Q4_K_BYTES, struct kt_prep, kt_prep_q4_k, KT_CHUNK, 2, sub16(A[0], A[1]), KX8_BODY(8, 2))
#define Q0_VALUE add16(fold64(A[4], A[6], A[0], A[2]), fold64(A[5], A[7], A[1], A[3]))
/* a chunk block by block, its 8 accumulators in 8 or 16 registers; on arm64 they would be 32, all it has, so there
 * two accumulators at a time (8 registers), each over the chunk's blocks in order: the same operations */
#if defined(NN_NEON)
#define Q0_BODY                                                                                                     \
    lanes16 d[Q0_CHUNK];                                                                                            \
    for (int b = 0; b < c; b++) d[b] = scale16(ld16f(P.d[b]), f16s(xr + (size_t)b * Q8_0_BYTES));                   \
    for (int k = 0; k < QK8_0 / 4; k += 2) {                                                                        \
        lanes16 s0 = acc[k], s1 = acc[k + 1];                                                                       \
        for (int b = 0; b < c; b++) {                                                                               \
            const uint8_t *x4 = xr + (size_t)b * Q8_0_BYTES + 2 + 4 * k;                                            \
            const lanes16 db = d[b];                                                                                \
            s0 = fma16(cvt16(dp4s(P.sw[b][k], P.q[b][k][0], rd32(x4))), db, s0);                                    \
            s1 = fma16(cvt16(dp4s(P.sw[b][k + 1], P.q[b][k + 1][0], rd32(x4 + 4))), db, s1);                        \
        }                                                                                                           \
        acc[k] = s0;                                                                                                \
        acc[k + 1] = s1;                                                                                            \
    }
#else
#define Q0_BODY                                                                                                     \
    for (int b = 0; b < c; b++) {                                                                                   \
        const uint8_t *xb = xr + (size_t)b * Q8_0_BYTES;                                                            \
        const lanes16 d = scale16(ld16f(P.d[b]), f16s(xb));                                                         \
        for (int k = 0; k < QK8_0 / 4; k++)                                                                         \
            acc[k] = fma16(cvt16(dp4s(P.sw[b][k], P.q[b][k][0], rd32(xb + 2 + 4 * k))), d, acc[k]);                 \
    }
#endif
#define OP_Q0(NAME, TYPE, WBYTES)                                                                                   \
    OP_CHUNK_FN(NAME, QK8_0, Q8_0_BYTES, WBYTES, struct q0_prep, q0_prep_##TYPE, Q0_CHUNK, 8, Q0_VALUE, Q0_BODY)
OP_Q0(q8_0o, q8_0, Q8_0_BYTES)
OP_Q0(q5_0o, q5_0, Q5_0_BYTES)
OP_Q0(iq4_nlo, iq4_nl, IQ4_NL_BYTES)
OP_Q0(q4_0o, q4_0, Q4_0_BYTES)
/* a repacked IQ4_NL's or Q4_0's gemm (ggml_gemm_iq4_nl_8x8_q8_0 / _q4_0_8x8_q8_0, AVX-512 or AVX2:
 * gemm_q4_b32_8x8_q8_0_lut_avx): per block the integer sum of its 32 products, acc = FMA(isum, dw·dx, acc) — for each
 * output what its gemv does */
#define Q0X8_BODY                                                                                                   \
    const lanes16 d = scale16(ld16f(P.d[b]), f16s(xb));                                                             \
    ilanes16 s = splat16i(0);                                                                                       \
    for (int k = 0; k < QK8_0 / 4; k++) s = dp4s_add(s, P.sw[b][k], P.q[b][k][0], rd32(xb + 2 + 4 * k));           \
    acc[0] = fma16(cvt16(s), d, acc[0]);
OP_FN(iq4_nlx8o, QK8_0, Q8_0_BYTES, IQ4_NL_BYTES, struct q0_prep, q0_prep_iq4_nl, Q0_CHUNK, 1, A[0], Q0X8_BODY)
OP_FN(q4_0x8o, QK8_0, Q8_0_BYTES, Q4_0_BYTES, struct q0_prep, q0_prep_q4_0, Q0_CHUNK, 1, A[0], Q0X8_BODY)
/* OP_LIN(NAME): lin_NAME, op_NAME over every input row; OP_EXPORT(NAME): that, and the nn_linear_NAME of a type whose
 * every batch it is */
#define OP_LIN(NAME) static void lin_##NAME(const struct lin *a, int j0, int j1) { op_##NAME(a, j0, j1, a->rows); }
#define OP_EXPORT(NAME) OP_LIN(NAME) LIN_EXPORT(NAME, LINEAR(lin_##NAME, OP_LANES))
OP_LIN(q8_0o)
OP_LIN(q5_0o)
OP_LIN(iq4_nlo)
OP_LIN(iq4_nlx8o)
OP_LIN(q4_0o)
OP_LIN(q4_0x8o)
OP_EXPORT(q2_kt)
OP_EXPORT(q3_kt)
OP_EXPORT(q4_kt)
OP_EXPORT(q5_kt)
OP_EXPORT(q6_kt)
OP_EXPORT(iq4_xst)
/* FAST_PICK(TYPE), first in the exported function of a type over Q8_0 input: where NN_FAST, unless exact was asked for,
 * fast_linear.h's kernels, and nothing after it runs. */
#if NN_FAST
#include "fast_linear.h"
#define FAST_PICK(TYPE)                                                                                             \
    if (!exact_only) {                                                                                              \
        if (rows == 1 && d_in / QK8_0 <= Q8_ROW_MAX) { LINEAR(lin_##TYPE##fr, 1) }                                  \
        else { LINEAR(lin_##TYPE##f, FQ_WR) }                                                                       \
        return;                                                                                                     \
    }
#else
#define FAST_PICK(TYPE)
#endif
/* Q8_0 / Q5_0 / Q4_0: OP_LANES input rows or more as the outer product, 2 … OP_LANES − 1 in the row tiles, one row (a
 * step) row by row (the same bits). IQ4_NL the same from 2 rows (tinyBLAS); one row is its vec_dot (dot_iq4_nl), at
 * any length. */
#define Q8_PICK(NAME)                                                                                               \
    FAST_PICK(NAME)                                                                                                 \
    if (rows >= OP_LANES) { LINEAR(lin_##NAME##o, OP_LANES) }                                                       \
    else if (rows == 1 && d_in / QK8_0 <= Q8_ROW_MAX) { LINEAR(lin_##NAME##r, 1) }                                  \
    else { LINEAR(lin_##NAME, 1) }
LIN_EXPORT(q8_0, Q8_PICK(q8_0))
LIN_EXPORT(q5_0, Q8_PICK(q5_0))
LIN_EXPORT(q4_0, Q8_PICK(q4_0))
LIN_EXPORT(iq4_nl, FAST_PICK(iq4_nl)
                   if (rows >= OP_LANES) { LINEAR(lin_iq4_nlo, OP_LANES) }
                   else if (rows == 1) { LINEAR(lin_iq4_nlr, 1) }
                   else { LINEAR(lin_iq4_nl, 1) })

/* the same weights as llama.cpp computes them once repacked (d_out a multiple of 8; the rows stay in the file's
 * layout, only the arithmetic is the repacked kernel's). Its mul_mat (repack.cpp, forward_mul_mat_one_chunk) takes
 * every input row of the batch at once: the gemm over the first rows − rows % 4 (the K-quant tiles), the gemv over
 * the rest. (The gemv's rows 8 weight rows at a time: d_out is a multiple of 8, as for llama.cpp's repacking —
 * kernels.lua refuses another; the pool's chunks are whole groups of 16, the last ending at d_out.) Q2_K's and
 * Q4_K's, one body. */
#define KX8_LINEAR(NAME, WBYTES)                                                                                    \
    LINEAR_FN(NAME, OP_LANES,                                                                                       \
        const size_t xb = (size_t)(d_in / QK_K) * Q8_K_BYTES, wb = (size_t)(d_in / QK_K) * (WBYTES);                \
        op_##NAME##g(a, j0, j1, rows - rows % 4);                                                                   \
        for (int r = rows - rows % 4; r < rows; r++) {                                                              \
            const uint8_t *xr = (const uint8_t *)xq + (size_t)r * xb;                                               \
            float *y = out + (size_t)r * d_out;                                                                     \
            for (int j = j0; j + 8 <= j1; j += 8) {                                                                 \
                float s[8];                                                                                         \
                NAME##_gemv8(xr, (const uint8_t *)W + (size_t)j * wb, wb, d_in, s);                                 \
                for (int i = 0; i < 8; i++) y[j + i] = canon(bias ? s[i] + bias[j + i] : s[i]);                     \
            }                                                                                                       \
        })
KX8_LINEAR(q2_kx8, Q2_K_BYTES)
KX8_LINEAR(q4_kx8, Q4_K_BYTES)
/* The repacked types of 32-value blocks over Q8_0 input (ggml_gemv_iq4_nl_8x8_q8_0 / _q4_0_8x8_q8_0 / their gemm,
 * x86's gemv_q4_b32_8x8_q8_0_lut_avx / gemm_…: the values by a table — IQ4_NL's levels, Q4_0's nibbles stored ^ 8 and
 * sign-extended, which is nibble − 8 — d_out a multiple of 8): per block one integer, the
 * sum of its 32 products, and acc = FMA(isum, dw·dx, acc). The gemm does for each output exactly what the gemv does,
 * so the batch's rows need not be split as the K-quants' are: OP_LANES rows or more go to the outer product
 * (Q0X8_BODY), fewer each through Q0X8_GEMV — 8 weight rows at a time, each read straight through, Q0X8_CHUNK blocks
 * of integers before their floats (as GEMV8_FN). TYPE: the type not repacked, whose FAST_PICK this one takes too. */
#define Q0X8_CHUNK 32
#define Q0X8_GEMV(NAME, TYPE, WBYTES, VALS)                                                                         \
    static void NAME##_gemv8(const uint8_t *x, const uint8_t *w, size_t wrow, int n, float *out) {                  \
        v8f acc = { 0 };                                                                                            \
        const int nb = n / QK8_0;                                                                                   \
        for (int b0 = 0; b0 < nb; b0 += Q0X8_CHUNK) {                                                               \
            const int c = nb - b0 < Q0X8_CHUNK ? nb - b0 : Q0X8_CHUNK;                                              \
            v8i32 isum[Q0X8_CHUNK];                                                                                 \
            uint16_t dh[Q0X8_CHUNK][8];                                                                             \
            for (int r = 0; r < 8; r++) {                                                                           \
                const uint8_t *wr = w + (size_t)r * wrow + (size_t)b0 * (WBYTES), *xb = x + (size_t)b0 * Q8_0_BYTES; \
                for (int b = 0; b < c; b++, wr += (WBYTES), xb += Q8_0_BYTES) {                                     \
                    isum[b][r] = ilanes_sum(ilanes32v(VALS(wr), ld32i(xb + 2)));                                    \
                    dh[b][r] = rd16(wr);                                                                            \
                }                                                                                                   \
            }                                                                                                       \
            for (int b = 0; b < c; b++) {                                                                           \
                const v8f dd = f16x8(dh[b]) * f16s(x + (size_t)(b0 + b) * Q8_0_BYTES);                              \
                const v8f fi = __builtin_convertvector(isum[b], v8f);                                               \
                v8f a;                                                                                              \
                for (int l = 0; l < 8; l++) a[l] = FMA(fi[l], dd[l], acc[l]);                                       \
                acc = a;                                                                                            \
            }                                                                                                       \
        }                                                                                                           \
        __builtin_memcpy(out, &acc, 32);                                                                            \
    }                                                                                                               \
    static void lin_##NAME##r(const struct lin *a, int j0, int j1) {                                                \
        LIN_UNPACK;                                                                                                 \
        const size_t xs = (size_t)(d_in / QK8_0) * Q8_0_BYTES, ws = (size_t)(d_in / QK8_0) * (WBYTES);              \
        for (int r = 0; r < rows; r++) {                                                                            \
            const uint8_t *xr = (const uint8_t *)xq + (size_t)r * xs;                                               \
            float *y = out + (size_t)r * d_out;                                                                     \
            for (int j = j0; j + 8 <= j1; j += 8) {                                                                 \
                float s[8];                                                                                         \
                NAME##_gemv8(xr, (const uint8_t *)W + (size_t)j * ws, ws, d_in, s);                                 \
                for (int i = 0; i < 8; i++) y[j + i] = canon(bias ? s[i] + bias[j + i] : s[i]);                     \
            }                                                                                                       \
        }                                                                                                           \
    }                                                                                                               \
    LIN_EXPORT(NAME, FAST_PICK(TYPE)                                                                                \
                     if (rows >= OP_LANES) { LINEAR(lin_##NAME##o, OP_LANES) } else { LINEAR(lin_##NAME##r, 8) })
Q0X8_GEMV(iq4_nlx8, iq4_nl, IQ4_NL_BYTES, iq4_nl_values)
Q0X8_GEMV(q4_0x8, q4_0, Q4_0_BYTES, q4_0_values)

/* ── dequantisation: n values (a multiple of the block) to floats, in ggml's order of operations (ggml's floats bit
 * for bit, but a NaN is always 0x7fc00000: canon) ───────────────────────────────────────────────────────────────── */
void nn_dequant_f16(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int i = 0; i < n; i++) out[i] = canon(f16_to_f32(rd16(p + 2 * i)));
}
void nn_dequant_bf16(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int i = 0; i < n; i++) out[i] = canon(bf16_to_f32(rd16(p + 2 * i)));
}
/* blocks of 32, a value times the block's scale (ggml's dequantize_row_q8_0, _q5_0, _iq4_nl, _q4_0) */
#define DEQUANT_Q0(NAME, WBYTES, VALS)                                                                              \
    void nn_dequant_##NAME(const void *src, int n, float *out) {                                                    \
        const uint8_t *p = (const uint8_t *)src;                                                                    \
        for (int b = 0; b < n / QK8_0; b++, p += (WBYTES), out += QK8_0) {                                          \
            const float d = f16_to_f32(rd16(p));                                                                    \
            const bytes32 v = VALS(p);                                                                              \
            int8_t q[QK8_0];                                                                                        \
            __builtin_memcpy(q, &v, QK8_0);                                                                         \
            for (int j = 0; j < QK8_0; j++) out[j] = canon((float)q[j] * d);                                        \
        }                                                                                                           \
    }
DEQUANT_Q0(q8_0, Q8_0_BYTES, q8_0_values)
DEQUANT_Q0(q5_0, Q5_0_BYTES, q5_0_values)
DEQUANT_Q0(iq4_nl, IQ4_NL_BYTES, iq4_nl_values)
DEQUANT_Q0(q4_0, Q4_0_BYTES, q4_0_values)
/* (ggml's dequantize_row_q2_K: per group of 16 dl = d·scale, ml = dmin·min, then dl·value − ml) */
void nn_dequant_q2_k(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK_K; b++, p += Q2_K_BYTES) {
        const float d = f16_to_f32(rd16(p + 80)), min = f16_to_f32(rd16(p + 82));
        for (int e = 0; e < QK_K; e++) {
            const float dl = d * (float)(p[e / 16] & 15), ml = min * (float)(p[e / 16] >> 4);
            const int v = (p[16 + 32 * (e / 128) + e % 32] >> (2 * (e % 128 / 32))) & 3;
            out[e] = canon(dl * (float)v - ml);
        }
        out += QK_K;
    }
}
/* (ggml's dequantize_row_q3_K: per group of 16, dl = d·(scale − 32), then each value dl·(2 bits − (hbit ? 0 : 4))) */
void nn_dequant_q3_k(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK_K; b++, p += Q3_K_BYTES) {
        const float d = f16_to_f32(rd16(p + 108));
        int8_t sc[16];
        q3k_scales(p, sc);
        for (int e = 0; e < QK_K; e++) {
            const int h = e / 128, j = e % 128 / 32, l = e % 32;
            const float dl = d * (float)sc[e / 16];
            const int v = ((p[32 + 32 * h + l] >> (2 * j)) & 3) - (((p[l] >> (4 * h + j)) & 1) ? 0 : 4);
            out[e] = canon(dl * (float)v);
        }
        out += QK_K;
    }
}
/* (ggml's dequantize_row_q4_K and _q5_K, one but for the 5th bit: per group of 32 d·scale·value − dmin·min; five:
 * blocks of Q5_K, value 64k + i's 5th bit qh[i % 32]'s bit 2k + i / 32, the nibbles after qh) */
static inline __attribute__((always_inline)) void dequant_k4(const uint8_t *p, int n, float *out, const int five) {
    for (int b = 0; b < n / QK_K; b++, p += five ? Q5_K_BYTES : Q4_K_BYTES) {
        const float d = f16_to_f32(rd16(p)), min = f16_to_f32(rd16(p + 2));
        const uint8_t *qh = p + 16, *q = five ? p + 48 : p + 16;
        for (int g = 0; g < 8; g += 2, q += 32) {   /* (two groups in 32 bytes: the low nibbles, then the high) */
            int sc, m;
            scale_min_k4(g, p + 4, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            scale_min_k4(g + 1, p + 4, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++) *out++ = canon(d1 * ((q[l] & 0x0f) + (five ? ((qh[l] >> g) & 1) * 16 : 0)) - m1);
            for (int l = 0; l < 32; l++) *out++ = canon(d2 * ((q[l] >> 4) + (five ? ((qh[l] >> (g + 1)) & 1) * 16 : 0)) - m2);
        }
    }
}
void nn_dequant_q4_k(const void *src, int n, float *out) { dequant_k4((const uint8_t *)src, n, out, 0); }
void nn_dequant_q5_k(const void *src, int n, float *out) { dequant_k4((const uint8_t *)src, n, out, 1); }
void nn_dequant_q6_k(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK_K; b++, p += Q6_K_BYTES) {
        const float d = f16_to_f32(rd16(p + 208));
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
/* (ggml's dequantize_row_iq4_xs: per group of 32 dl = d·(ls − 32), each value dl·level) */
void nn_dequant_iq4_xs(const void *src, int n, float *out) {
    const uint8_t *p = (const uint8_t *)src;
    for (int b = 0; b < n / QK_K; b++, p += IQ4_XS_BYTES, out += QK_K) {
        const float d = f16_to_f32(rd16(p));
        for (int g = 0; g < 8; g++) {
            const float dl = d * (float)iq4xs_scale(p, g);
            const uint8_t *q = p + 8 + 16 * g;
            for (int j = 0; j < 16; j++) {
                out[32 * g + j] = canon(dl * (float)KVALUES_IQ4[q[j] & 15]);
                out[32 * g + 16 + j] = canon(dl * (float)KVALUES_IQ4[q[j] >> 4]);
            }
        }
    }
}

/* ── the graph's other operations, as ggml-cpu computes them (ops.cpp, vec.h, vec.cpp) ─────────────────────────────
 * Each takes rows: ggml computes a batch's rows one by one with the same arithmetic as one row (plan 7.4). */

/* RMS_NORM then MUL by the weight, rows of n: each x·x a float, summed in a double; mean = (float)(sum / n);
 * scale = 1/sqrtf(mean + eps); out = (x·scale)·w. Rows over the pool (rows_par). */
struct rms { const float *x, *w; float *out; int n; float eps; };
static inline float rms_scale(const float *x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    const float mean = (float)(sum / n);
    return 1.0f / sqrtf(mean + eps);
}
static void rms_rows(const void *ctx, int r0, int r1) {
    const struct rms *a = (const struct rms *)ctx;
    const int n = a->n;
    for (int r = r0; r < r1; r++) {
        const float *x = a->x + (size_t)r * n, *w = a->w;
        float *out = a->out + (size_t)r * n;
        const float scale = rms_scale(x, n, a->eps);
        for (int i = 0; i < n; i++) out[i] = canon((x[i] * scale) * w[i]);
    }
}
void nn_rms_norm(const float *x, int rows, int n, float eps, const float *w, float *out) {
    const struct rms a = { x, w, out, n, eps };
    rows_par(rms_rows, &a, rows, n);
}

/* ROPE's cache for rows positions pos, pos + 1, … (ggml_rope_cache_init without scaling, per row of a batch):
 * theta_scale = powf(freq_base, −2/n_dims); theta = the position, then ·theta_scale per pair; cache[2i] = cosf(theta),
 * cache[2i+1] = sinf(theta) (libm's, as ggml) — n_dims / 2 pairs a row, rows of n_dims floats */
void nn_rope_cache(int pos, int rows, float freq_base, int n_dims, float *cache) {
    const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
    for (int r = 0; r < rows; r++, cache += n_dims) {
        float theta = (float)(pos + r);
        for (int i = 0; i < n_dims / 2; i++) {
            cache[2 * i] = canon(cosf(theta));
            cache[2 * i + 1] = canon(sinf(theta));
            theta = theta * theta_scale;
        }
    }
}

/* ROPE in place on rows of heads × hd values, row r with cache row r (n_dims floats), the pairs as nnkern.h says:
 * x0' = x0·cos − x1·sin, x1' = x0·sin + x1·cos as GCC compiled ggml's rotate_pairs for either kind of pairs — the first
 * product of each fused with the second rounded. Rows over the pool (rows_par). */
struct rope { float *x; const float *cache; int heads, hd, n_dims; };
static inline __attribute__((always_inline)) void rope_pair(float *p0, float *p1, const float *cs) {
    const float x0 = *p0, x1 = *p1, c = cs[0], s = cs[1];
    *p0 = canon(FMA(x0, c, -(x1 * s)));
    *p1 = canon(FMA(x0, s, x1 * c));
}
/* halves is a constant at each call, so each kind is a function of its own. Only the halves are told apart by restrict:
 * neighbours reached through two such pointers are no longer seen to lie side by side, and took 2 to 14 % longer */
static inline __attribute__((always_inline)) void rope_turn(const struct rope *a, int r0, int r1, const int halves) {
    const int hd = a->hd, np = a->n_dims / 2;
    for (int r = r0; r < r1; r++) {
        const float *cache = a->cache + (size_t)r * a->n_dims;
        float *x = a->x + (size_t)r * a->heads * hd;
        for (int h = 0; h < a->heads; h++, x += hd) {
            if (halves) {
                float *restrict first = x, *restrict second = x + np;
                const float *restrict cs = cache;
                for (int i = 0; i < np; i++) rope_pair(first + i, second + i, cs + 2 * i);
            } else {
                for (int i = 0; i < np; i++) rope_pair(x + 2 * i, x + 2 * i + 1, cache + 2 * i);
            }
        }
    }
}
static void rope_rows(const void *ctx, int r0, int r1) { rope_turn((const struct rope *)ctx, r0, r1, 0); }
static void rope_rows_halves(const void *ctx, int r0, int r1) { rope_turn((const struct rope *)ctx, r0, r1, 1); }
void nn_rope(float *x, int rows, int heads, int hd, int n_dims, int halves, const float *cache) {
    const struct rope a = { x, cache, heads, hd, n_dims };
    rows_par(halves ? rope_rows_halves : rope_rows, &a, rows, heads * n_dims);
}

/* FWHT in place (plan 7.11): each run of n values (n a power of 2) of rows of width values times the n × n Hadamard
 * matrix over √n — what llama.cpp does to q and k before a quantised K cache (llama_mul_mat_hadamard; ggml's
 * ggml_compute_forward_fwht): every value ·(1/√n), then log2 n rounds of u + v, u − v. Each is one rounded operation on
 * the same two values in any order, so the vector width can't change a bit. Rows over the pool (rows_par). */
struct fwht { float *x; int width, n; };
static void fwht_rows(const void *ctx, int r0, int r1) {
    const struct fwht *a = (const struct fwht *)ctx;
    const int n = a->n;
    const float scale = 1.0f / sqrtf((float)n);
    float *x = a->x + (size_t)r0 * a->width, *end = a->x + (size_t)r1 * a->width;
    for (; x < end; x += n) {
        for (int i = 0; i < n; i++) x[i] *= scale;
        for (int len = 1; len < n; len *= 2)
            for (int i = 0; i < n; i += 2 * len) {
                float *restrict p = x + i, *restrict q = x + i + len;
                for (int j = 0; j < len; j++) {
                    const float u = p[j], v = q[j];
                    p[j] = u + v;
                    q[j] = u - v;
                }
            }
        for (int i = 0; i < n; i++) x[i] = canon(x[i]);
    }
}
void nn_fwht(float *x, int rows, int width, int n) {
    const struct fwht a = { x, width, n };
    rows_par(fwht_rows, &a, rows, width);
}

/* ADD in place (the residual): x = x + y, n values (each value on its own: runs of them over the pool) */
struct add { float *x; const float *y; };
static void add_range(const void *ctx, int i0, int i1) {
    const struct add *a = (const struct add *)ctx;
    for (int i = i0; i < i1; i++) a->x[i] = canon(a->x[i] + a->y[i]);
}
void nn_add(float *x, const float *y, int n) {
    const struct add a = { x, y };
    rows_par(add_range, &a, n, 1);
}

/* ggml_v_expf (AVX-512: ARM's routine, ~1.5 ulp; |n| > 192 flushes to 0 or infinity), one lane — v_expf8's lanes
 * where the CPU has neither NEON nor AVX2 and FMA (compiled only there) */
#if !(defined(__AVX2__) && defined(__FMA__)) && !defined(NN_NEON)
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
#endif

/* v_expf on 8 lanes at once (plan 7.3): the same operations lane by lane — each FMA one vfmadd (FMA(−n, c, x) is
 * vfnmadd: −(n·c) + x, the same single rounding), j·2^n in doubles rounded once to floats, then the |n| > 192 lanes
 * blended in as v_expf returns them — so the same floats. A NaN lane needs nothing: vcvttps2dq gives 0x80000000,
 * + 1023 sign-extended and shifted by 52 leaves the exponent 0x3ff, so j's NaN (x's, quieted, as v_expf returns n)
 * is multiplied by 1.0 and comes out unchanged. (v_expf's own test exists because C's (int)NaN is undefined.) The
 * 192 bound is ggml's; 2^±192 times j is already ±inf / 0 as a float, so the bound's exact value can't show; nor
 * can the first FMA's fusing: 0x1.62e4p-1 has 17 bits and n at most 8, so n·c is exact (Cody–Waite's split). On arm64
 * the same steps on 4 lanes at a time; without either, v_expf lane by lane. */
static inline v8f v_expf8(v8f x) {
#if defined(NN_NEON)
    /* (4 lanes at a time; fcvtzs gives 0 for a NaN lane: j times 2^0) */
    float32x4_t v[2];
    __builtin_memcpy(v, &x, 32);
    for (int h = 0; h < 2; h++) {
        const float32x4_t r = vdupq_n_f32(0x1.8p23f), one = vdupq_n_f32(1.0f);
        const float32x4_t n = vsubq_f32(vfmaq_f32(r, v[h], vdupq_n_f32(0x1.715476p+0f)), r);
        const float32x4_t b = vfmsq_f32(vfmsq_f32(v[h], n, vdupq_n_f32(0x1.62e4p-1f)), n, vdupq_n_f32(0x1.7f7d1cp-20f));
        const float32x4_t u = vmulq_f32(b, b);
        const float32x4_t hi = vfmaq_f32(vdupq_n_f32(0x1.573e2ep-5f), vdupq_n_f32(0x1.0e4020p-7f), b);
        const float32x4_t mid = vfmaq_f32(vdupq_n_f32(0x1.fffdb6p-2f), vdupq_n_f32(0x1.555e66p-3f), b);
        const float32x4_t j = vfmaq_f32(vfmaq_f32(one, vdupq_n_f32(0x1.ffffecp-1f), b), vfmaq_f32(mid, hi, u), u);
        const int32x4_t e = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(1023));
        const float64x2_t p0 = vreinterpretq_f64_s64(vshlq_n_s64(vmovl_s32(vget_low_s32(e)), 52));
        const float64x2_t p1 = vreinterpretq_f64_s64(vshlq_n_s64(vmovl_high_s32(e), 52));
        const float32x4_t y = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(j)), p0)),
                                                vmulq_f64(vcvt_high_f64_f32(j), p1));
        const float32x4_t past = vbslq_f32(vclezq_f32(n), vdupq_n_f32(0.0f), vdupq_n_f32(INFINITY));
        v[h] = vbslq_f32(vcagtq_f32(n, vdupq_n_f32(192.0f)), past, y);
    }
    __builtin_memcpy(&x, v, 32);
    return x;
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 X = (__m256)x, r = _mm256_set1_ps(0x1.8p23f);
    const __m256 n = _mm256_sub_ps(_mm256_fmadd_ps(X, _mm256_set1_ps(0x1.715476p+0f), r), r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                      _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), X));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_fmadd_ps(_mm256_set1_ps(0x1.ffffecp-1f), b, _mm256_set1_ps(1.0f)));
    /* (2^n as a double's exponent: (int)n + 1023 << 52; lanes with |n| > 192 are replaced below; a NaN lane comes
     * out as it is, see above) */
    const __m256i e = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(1023));
    const __m256d p0 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(e)), 52));
    const __m256d p1 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm256_extracti128_si256(e, 1)), 52));
    __m256 y = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(j, 1)), p1)),
                               _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(j)), p0)));
    const __m256 big = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), n), _mm256_set1_ps(192.0f), _CMP_GT_OQ);
    const __m256 low = _mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ);
    return (v8f)_mm256_blendv_ps(y, _mm256_blendv_ps(_mm256_set1_ps(INFINITY), _mm256_setzero_ps(), low), big);
#else
    v8f y;
    for (int l = 0; l < 8; l++) y[l] = v_expf(x[l]);
    return y;
#endif
}
/* canon on 8 lanes */
static inline v8f canon8(v8f v) {
#if defined(NN_NEON)
    float32x4_t h[2];
    __builtin_memcpy(h, &v, 32);
    for (int i = 0; i < 2; i++) h[i] = canon4(h[i]);
    __builtin_memcpy(&v, h, 32);
    return v;
#else
    v8f r;
    for (int l = 0; l < 8; l++) r[l] = canon(v[l]);
    return r;
#endif
}

/* SWIGLU (ggml_vec_swiglu_f32, AVX-512) on rows of n: out = silu(g)·u, each row 16 values at a time by ggml_v_silu
 * (x / (1 + v_expf(0 − x)), on 8 lanes by v_expf8), its rest by x / (1 + expf(−x)) (libm's, as ggml); out may be u.
 * Over the pool (rows_par_min) from SWIGLU_MIN values: one row in runs of whole sixteens (the last one to n, with the
 * rest), rows whole rows each. Every value goes the way it goes on one thread. */
struct swiglu { const float *g, *u; float *out; int n; };
/* values i … n − 1: silu(g)·u, or silu(g) where u is NULL */
static inline __attribute__((always_inline)) void gated_silu(const float *g, const float *u, float *out, int i, int n) {
    for (; i + 15 < n; i += 16)
        for (int h = 0; h < 16; h += 8) {
            v8f gv;
            __builtin_memcpy(&gv, g + i + h, 32);
            const v8f zero = { 0 }, one = { 1, 1, 1, 1, 1, 1, 1, 1 };
            v8f r = gv / (one + v_expf8(zero - gv));
            if (u) {
                v8f uv;
                __builtin_memcpy(&uv, u + i + h, 32);
                r = r * uv;
            }
            r = canon8(r);
            __builtin_memcpy(out + i + h, &r, 32);
        }
    for (; i < n; i++) {
        const float r = g[i] / (1.0f + expf(-g[i]));
        out[i] = canon(u ? r * u[i] : r);
    }
}
/* (both calls written out: in each the compiler knows whether there is a u, so neither loop asks for every value) */
static void swiglu_range(const float *g, const float *u, float *out, int i, int n) {
    if (u) gated_silu(g, u, out, i, n);
    else gated_silu(g, NULL, out, i, n);
}
static void swiglu_runs(const void *ctx, int r0, int r1) {   /* (one row's runs of 16) */
    const struct swiglu *a = (const struct swiglu *)ctx;
    swiglu_range(a->g, a->u, a->out, 16 * r0, r1 == a->n / 16 ? a->n : 16 * r1);
}
static void swiglu_rows(const void *ctx, int r0, int r1) {
    const struct swiglu *a = (const struct swiglu *)ctx;
    for (int r = r0; r < r1; r++) {
        const size_t o = (size_t)r * a->n;
        swiglu_range(a->g + o, a->u ? a->u + o : NULL, a->out + o, 0, a->n);
    }
}
#ifndef SWIGLU_MIN
#define SWIGLU_MIN 1024
#endif
void nn_swiglu(const float *g, const float *u, int rows, int n, float *out) {
    const struct swiglu a = { g, u, out, n };
    if (rows == 1 && n >= 16) rows_par_min(swiglu_runs, &a, n / 16, 16, SWIGLU_MIN);
    else rows_par_min(swiglu_rows, &a, rows, n, SWIGLU_MIN);
}
/* SILU (ggml_vec_silu_f32): out = silu(x), swiglu without the product; out may be x */
void nn_silu(const float *x, int rows, int n, float *out) { nn_swiglu(x, NULL, rows, n, out); }

/* SOFT_MAX_EXT for one row of attention scores, in place (ggml_compute_forward_soft_max_f32): s·scale, the max, then
 * exp(s − max) — 16 at a time by v_expf, each 16 reduced (reduce16) and added to a double, the rest by libm's expf
 * added one by one — and s·(float)(1/sum). The row is npad long in llama.cpp (its n_kv); the values past n are
 * masked (−inf): their exp is 0, so only where the runs of 16 end depends on npad. The max is taken 16 lanes at a
 * time: a max is exact in any order, and a NaN in the row makes every output NaN whichever max it meets. */
void nn_softmax(float *s, int n, int npad, float scale) {
    int i = 0;
    lanes16 mv = splat16(-INFINITY);
    for (; i + 16 <= n; i += 16) {
        const lanes16 v = scale16(ld16f(s + i), scale);
        st16f(s + i, v);
        mv = max16(v, mv);
    }
    float max = -INFINITY;
    for (int l = 0; l < 16; l++) if (lane16(&mv, l) > max) max = lane16(&mv, l);
    for (; i < n; i++) {
        s[i] = s[i] * scale;
        if (s[i] > max) max = s[i];
    }
    double sum = 0.0;
    i = 0;
    for (; i + 15 < npad && i + 16 <= n; i += 16) {   /* (whole runs of 16 below n) */
        float e[16];
        for (int h = 0; h < 16; h += 8) {
            v8f d;
            __builtin_memcpy(&d, s + i + h, 32);
            const v8f v = v_expf8(d - max);
            __builtin_memcpy(e + h, &v, 32);
        }
        __builtin_memcpy(s + i, e, 64);
        sum += (double)reduce16(e);
    }
    if (i + 15 < npad && i < n) {   /* (the run of 16 that n ends in: its masked lanes 0) */
        float e[16];
        for (int h = 0; h < 16; h += 8) {
            v8f d = { 0 };
            for (int l = 0; l < 8; l++) if (i + h + l < n) d[l] = s[i + h + l] - max;
            const v8f v = v_expf8(d);
            for (int l = 0; l < 8; l++) e[h + l] = i + h + l < n ? v[l] : 0.0f;
        }
        for (int l = 0; l < 16 && i + l < n; l++) s[i + l] = e[l];
        sum += (double)reduce16(e);
        i += 16;
    }
    for (; i < n; i++) {
        s[i] = expf(s[i] - max);
        sum += (double)s[i];
    }
    const float inv = (float)(1.0 / sum);
    for (int j = 0; j < n; j++) s[j] = canon(s[j] * inv);
}

/* Attention's V·p for one row (the generation step; llama.cpp without flash attention: kqv = mul_mat(V^T, kq), for
 * one token a ggml_vec_dot over its n_kv = npad positions for each output d, the positions past n masked, so their
 * p is 0). The cache holds V transposed, as llama.cpp's does, in blocks of NN_KV_BLOCK positions (nnkern.h: output
 * d's positions of a block together at V + d·NN_KV_BLOCK values, the next block bs bytes on; OFF_KV). Per output, ggml_vec_dot_f32 / _f16's 64 lanes over the positions below np = npad & ~63 (position j →
 * lane j mod 64 = vector (j mod 64) / 16, element j mod 16), reduce64, then the positions np … n−1 as dot_f32f /
 * dot_f16h add their rest — F32: products rounded and added in a float, the last (npad − np) mod 4 fused; F16: float
 * products added in a double. The lanes stop at lim = min(np, n): a masked position's 0·V adds nothing to them.
 *   vt_lanes: nd (1–4) outputs from d0, p's 16 values loaded once for the nd of them; the last lim mod 16 positions a
 * partial load (zeros past lim, nothing past it read). Out: each output's (s0 + s2) + (s1 + s3), reduce64's first
 * step, into T; vt_all then reduces 16 outputs at once (reduce16x16: reduce16v of each). p: floats (an F16 cache's
 * as F16 values); V: VW bytes a value, 16 of them LD16 / the first n LDP. */
#define VT_LANES(NAME, LD16, LDP, VW)                                                                               \
    static inline __attribute__((always_inline)) void NAME(const float *p, int lim, const uint8_t *V, size_t bs,     \
                                                          int d0, const int nd, lanes16 *T) {                      \
        lanes16 acc[4][4];                                                                                          \
        const uint8_t *row[4];                                                                                      \
        for (int m = 0; m < nd; m++) {                                                                              \
            for (int k = 0; k < 4; k++) acc[m][k] = splat16(0);                                                     \
            row[m] = V + (size_t)(d0 + m) * NN_KV_BLOCK * (VW);                                                     \
        }                                                                                                           \
        int j = 0;                                                                                                  \
        for (; j + 64 <= lim; j += 64)                                                                              \
            for (int k = 0; k < 4; k++) {                                                                           \
                const lanes16 pv = ld16f(p + j + 16 * k);                                                           \
                for (int m = 0; m < nd; m++) acc[m][k] = fma16(pv, LD16(row[m] + OFF_KV(j + 16 * k, VW, bs)), acc[m][k]); \
            }                                                                                                       \
        for (; j + 16 <= lim; j += 16) {                                                                            \
            const int k = (j & 63) >> 4;                                                                            \
            const lanes16 pv = ld16f(p + j);                                                                        \
            for (int m = 0; m < nd; m++) acc[m][k] = fma16(pv, LD16(row[m] + OFF_KV(j, VW, bs)), acc[m][k]);        \
        }                                                                                                           \
        if (j < lim) {                                                                                              \
            const int k = (j & 63) >> 4;                                                                            \
            const lanes16 pv = ld16f_part((const uint8_t *)(p + j), lim - j);                                       \
            for (int m = 0; m < nd; m++) acc[m][k] = fma16(pv, LDP(row[m] + OFF_KV(j, VW, bs), lim - j), acc[m][k]); \
        }                                                                                                           \
        for (int m = 0; m < nd; m++) T[m] = fold64(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);                     \
    }
VT_LANES(vt_lanes_f32, ld16fb, ld16f_part, 4)
VT_LANES(vt_lanes_f16, ld16h, ld16h_part, 2)
#define VT_ALL(LANES, p, lim, V, bs, hd, out)                                                                       \
    do {                                                                                                            \
        int d_ = 0;                                                                                                 \
        for (; d_ + 16 <= (hd); d_ += 16) {                                                                         \
            lanes16 T[16];                                                                                          \
            for (int g = 0; g < 16; g += 4) LANES(p, lim, V, bs, d_ + g, 4, T + g);                                 \
            reduce16x16(T, (out) + d_);                                                                             \
        }                                                                                                           \
        for (; d_ < (hd); d_++) {                                                                                   \
            lanes16 T[1];                                                                                           \
            LANES(p, lim, V, bs, d_, 1, T);                                                                         \
            (out)[d_] = reduce16v(T[0]);                                                                            \
        }                                                                                                           \
    } while (0)
static inline float f32_at(const uint8_t *v) { float f; __builtin_memcpy(&f, v, 4); return f; }
static inline float f16_at(const uint8_t *v) { return f16_to_f32(rd16(v)); }

/* (V: the kv head's first channel, block 0; bs: from one block of V to the next, in bytes) */
static void vt_f32(const float *p, int n, int npad, const uint8_t *V, size_t bs, int hd, float *out) {
    const int np = npad & ~63, lim = np < n ? np : n;
    VT_ALL(vt_lanes_f32, p, lim, V, bs, hd, out);
    if (n > np) {
        const int fused = npad - ((npad - np) & 3);
        for (int d = 0; d < hd; d++) {
            const uint8_t *row = V + (size_t)d * NN_KV_BLOCK * 4;
            float acc = out[d];
            for (int j = np; j < n && j < fused; j++) acc = acc + p[j] * f32_at(row + OFF_KV(j, 4, bs));
            for (int j = fused; j < n; j++) acc = FMA(p[j], f32_at(row + OFF_KV(j, 4, bs)), acc);
            out[d] = acc;
        }
    }
    for (int d = 0; d < hd; d++) out[d] = canon(out[d]);
}
static void vt_f16(const float *p, int n, int npad, const uint8_t *V, size_t bs, int hd, float *out) {
    const int np = npad & ~63, lim = np < n ? np : n;
    VT_ALL(vt_lanes_f16, p, lim, V, bs, hd, out);
    if (n > np)
        for (int d = 0; d < hd; d++) {
            const uint8_t *row = V + (size_t)d * NN_KV_BLOCK * 2;
            double acc = (double)out[d];
            for (int j = np; j < n; j++) acc += (double)(p[j] * f16_at(row + OFF_KV(j, 2, bs)));
            out[d] = (float)acc;
        }
    for (int d = 0; d < hd; d++) out[d] = canon(out[d]);
}

/* The cache's V (nnkern.h: transposed, as llama.cpp's v_trans, in blocks of NN_KV_BLOCK positions): rows of width
 * values (a position's every kv head) as positions pos …, value c of row r to channel c of position pos + r — as
 * halves (f32_to_f16, the numbers nn_quant_f16 gives) or, in a cache of kind NN_KV_F32, as the floats' own bits. Runs
 * of channels over the pool. */
struct vstore { int f16, rows, width, pos; const float *x; uint8_t *Vc; };
static void vstore_range(const void *ctx, int c0, int c1) {
    const struct vstore *a = (const struct vstore *)ctx;
    const size_t w = a->f16 ? 2 : 4, bs = (size_t)a->width * NN_KV_BLOCK * w;
    for (int c = c0; c < c1; c++) {
        const float *x = a->x + c;
        uint8_t *o = a->Vc + (size_t)c * NN_KV_BLOCK * w;
        for (int r = 0; r < a->rows; r++) {
            uint8_t *e = o + OFF_KV(a->pos + r, w, bs);
            if (a->f16) wr16(e, f32_to_f16(x[(size_t)r * a->width]));
            else __builtin_memcpy(e, x + (size_t)r * a->width, 4);
        }
    }
}
void nn_store_v(int kv, const float *x, int rows, int width, void *Vc, int pos) {
    const struct vstore a = { kv != NN_KV_F32, rows, width, pos, x, (uint8_t *)Vc };
    rows_par(vstore_range, &a, width, rows);
}

/* One layer's attention for n rows (tokens) at once, every head (plan 7.3; rows and tiles plan 7.4): one call whose
 * items the pool's threads share — each output the same operations in the same order, so the same bits at any thread
 * count. The cache (nnkern.h): K position by position, llama.cpp's [positions][nkv][hd] (kv head h of position j at
 * (j·nkv + h)·hd values: floats, halves or, hd a multiple of 32, Q8_0 blocks); V transposed in blocks of NN_KV_BLOCK
 * positions (output d of kv head h, position j at ((j / NN_KV_BLOCK)·nkv·hd + h·hd + d)·NN_KV_BLOCK + j %
 * NN_KV_BLOCK: OFF_KV), floats or halves; kv says which (NN_KV_*); nkv = nh / group, head i reads kv head i / group.
 * The n rows are the last n of npos positions, already in the cache: row t sees vis = npos − n + t + 1 positions
 * (causal ≠ 0: a language model's mask), or every row all npos (causal = 0: BERT's — llama.cpp's build_attn_mha
 * without a cache, the same arithmetic with a mask that hides only the padding past npos).
 * Row t's head i: q at Q + (t·nh + i)·hd, out at A + (t·nh + i)·hd. An item is a block of NN_ATTN_BLOCK rows of one
 * head — the last blocks first (they see the most positions; the pool hands chunks out as threads free up). Scratch,
 * one slot per pool thread (its self), at S + self·NN_ATTN_BLOCK·(npad + hd): the block's scores, a row of npad each,
 * then its q in K's type (F16 values as floats, or Q8_0 blocks), a row of hd each. kq, kp: NULL, or n·nh rows of npad
 * floats whose first vis get row t, head i's scores before / probabilities after the softmax, at row t·nh + i
 * (llama.lua's trace).
 *   S = K · q              K F16: q as F16 values (quant_f16f: llama.cpp's mul_mat converts q to K's dot type);
 *                          n ≥ 2 and npad % 4 == 0: tinyBLAS (x16t_f16x16 tiles of rows × positions, m = n_kv) — a
 *                          tile of rows computes the positions its last row sees, which its earlier rows do not use;
 *                          else nn_linear_f16's row dot (dot_hf). K F32: nn_linear_f32's row dot (no tinyBLAS: q, a
 *                          permuted view, is not contiguous and needs no conversion), or kq_f32, the same dots 16
 *                          positions at a time. K Q8_0: q as Q8_0
 *                          (quant_q8_0), then nn_linear_q8_0's dot — ggml_vec_dot_q8_0_q8_0 for one row, tinyBLAS for
 *                          more, the same operations per score: q8r_q8_0 for one row, else tiles as F16's
 *   nn_softmax(S, vis, npad, scale); V F16: p as F16 values (llama.cpp converts kq to V's type)
 *   A = V · p              n ≥ 2 and hd % 4 == 0: tinyBLAS, F16 × F16 or F32 × F32 (x16v tiles of rows × outputs over
 *                          the positions the block's last row sees, each row's p 0 past its own: how far a row's
 *                          lanes run depends on the block, never on the tile, so every build gives the same bits);
 *                          else ggml_vec_dot over npad (vt_f16 / vt_f32)
 * n = 1 is the generation step. The pool's chunks are items (a job has at most 65535: then runs of them).
 * Where this is not llama.cpp's arithmetic: llama.cpp multiplies the V of every position a row does not see (masked:
 * past its own, up to npad) by p = 0 and adds it, so an infinite or NaN V there makes that row's output NaN; ours
 * reads at most the positions the row's block sees, below npos. Bit for bit whenever the cache holds finite values —
 * a V that is not finite comes from a model already computing infinities, whose own row is NaN in both — up to the
 * sign of an output that is 0 because an F32 cache's products underflowed: a lane that became −0 that way, which
 * llama.cpp's further 0·V may turn into +0. (And where NN_FAST: a block of rows as fast_attn.h computes it.) */
struct attn {
    struct nn_attn g;          /* the caller's arguments */
    int f16, vstep, nkv, k16, v16, fast, nblk, items, nchunks;   /* (f16: V as halves; vstep: attn_block's) */
};
/* An item: head i's rows t0 … t0 + nb − 1 (nb at most NN_ATTN_BLOCK), and where they are. */
struct attn_block {
    int i, t0, nb, vis0;       /* row t0 + r sees vis0 + r·vstep positions: vstep 1 causal, 0 every row all npos */
    int ys;                    /* from one row's q or output to the next row's, in floats */
    size_t kh, ks, bs;         /* K's bytes of one head at one position, from one position to the next; from one block
                                * of V to the next */
    const uint8_t *K, *V;      /* the head's */
    const float *Q;
    float *A, *S, *Qf;         /* the outputs; the thread's scratch: nb rows of npad scores, nb of q in K's type */
};
#define ATTN_VIS(r) (b->vis0 + (r) * a->vstep)
/* 4 rows of 4 floats at k, rows ks bytes apart, as columns at out (its rows 16 floats apart) */
static inline void transpose4(const uint8_t *k, size_t ks, float *out) {
#if defined(NN_NEON)
    #define ROW(m) vld1q_f32((const float *)(const void *)(k + (m) * ks))
    const float32x4x2_t p = vtrnq_f32(ROW(0), ROW(1)), q = vtrnq_f32(ROW(2), ROW(3));
    #undef ROW
    vst1q_f32(out, vcombine_f32(vget_low_f32(p.val[0]), vget_low_f32(q.val[0])));
    vst1q_f32(out + 16, vcombine_f32(vget_low_f32(p.val[1]), vget_low_f32(q.val[1])));
    vst1q_f32(out + 32, vcombine_f32(vget_high_f32(p.val[0]), vget_high_f32(q.val[0])));
    vst1q_f32(out + 48, vcombine_f32(vget_high_f32(p.val[1]), vget_high_f32(q.val[1])));
#elif defined(__AVX2__)
    #define ROW(m) _mm_loadu_ps((const float *)(const void *)(k + (m) * ks))
    __m128 r0 = ROW(0), r1 = ROW(1), r2 = ROW(2), r3 = ROW(3);
    #undef ROW
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
    _mm_storeu_ps(out, r0); _mm_storeu_ps(out + 16, r1); _mm_storeu_ps(out + 32, r2); _mm_storeu_ps(out + 48, r3);
#else
    for (int m = 0; m < 4; m++) for (int i = 0; i < 4; i++) __builtin_memcpy(out + 16 * i + m, k + m * ks + 4 * i, 4);
#endif
}
/* S = K · q for a cache of floats and heads of a multiple of 4 values but not of 64 (MiniLM's 32). dot_f32f adds the
 * values past its last 64 one after another, each product rounded, and a chain of additions can't be split into lanes;
 * so 16 positions go side by side, a lane each, every lane its own dot's operations in their order (plan 7.13). Only
 * for hd % 4 == 0: dot_f32f fuses the last hd mod 4 products, which the lanes here do not. The 16 positions' values
 * are put side by side once for the block's rows, which pays from KQ_MIN_ROWS rows, and where 16 lanes stay in
 * registers (LANE_REGS). A row's scores past the positions it sees are written too (as the tiles'): not used. */
#define KQ_MIN_ROWS 4
static void kq_f32(const struct attn *a, const struct attn_block *b) {
    const int hd = a->g.hd, np = hd & ~63, lim = ATTN_VIS(b->nb - 1);
    float T[64][16];
    for (int j = 0; j < lim; j += 16) {
        const int nj = lim - j < 16 ? lim - j : 16;
        const uint8_t *K = b->K + (size_t)j * b->ks;
        if (nj < 16) __builtin_memset(T, 0, sizeof T);
        int l4 = 0;
        for (; l4 + 4 <= nj; l4 += 4)
            for (int i = np; i < hd; i += 4) transpose4(K + (size_t)l4 * b->ks + 4 * (size_t)i, b->ks, &T[i - np][l4]);
        for (int l = l4; l < nj; l++) {
            const float *k = (const float *)(const void *)(K + (size_t)l * b->ks);
            for (int i = np; i < hd; i++) T[i - np][l] = k[i];
        }
        for (int r = 0; r < b->nb; r += 4) {   /* (4 rows at a time; past the last, row r again: not stored) */
            const int nr = b->nb - r < 4 ? b->nb - r : 4;
            const float *q[4];
            float s[4][16] = { { 0 } };
            for (int m = 0; m < 4; m++) q[m] = b->Q + (size_t)(m < nr ? r + m : r) * b->ys;
            for (int m = 0; np && m < nr; m++)
                for (int l = 0; l < nj; l++)
                    s[m][l] = dot_f32f(q[m], (const float *)(const void *)(K + (size_t)l * b->ks), np);
            lanes16 s0 = ld16f(s[0]), s1 = ld16f(s[1]), s2 = ld16f(s[2]), s3 = ld16f(s[3]);
            for (int i = np; i < hd; i++) {
                const lanes16 t = ld16f(T[i - np]);
                s0 = add16(s0, scale16(t, q[0][i])); s1 = add16(s1, scale16(t, q[1][i]));
                s2 = add16(s2, scale16(t, q[2][i])); s3 = add16(s3, scale16(t, q[3][i]));
            }
            st16f(s[0], s0); st16f(s[1], s1); st16f(s[2], s2); st16f(s[3], s3);
            for (int m = 0; m < nr; m++) {
                float *o = b->S + (size_t)(r + m) * a->g.npad + j;
                for (int l = 0; l < nj; l++) o[l] = canon(s[m][l]);
            }
        }
    }
}
/* S = K · q */
static inline __attribute__((always_inline)) void attn_scores(const struct attn *a, const struct attn_block *b) {
    const int hd = a->g.hd, npad = a->g.npad, nb = b->nb;
    const uint8_t *K = b->K;
    const size_t ks = b->ks;
    /* tiles of rows × positions, up to what a tile's last row sees; q (bytes), qs from one of its rows to the next */
    #define KQ_TILES(TILE, q, qs)                                                                                   \
        for (int r = 0; r < nb; r += TILE_RN) {                                                                     \
            const int nr = nb - r < TILE_RN ? nb - r : TILE_RN, lim = ATTN_VIS(r + nr - 1);                         \
            for (int j = 0; j < lim; j += TILE_RM) {                                                                \
                const int nm = lim - j < TILE_RM ? lim - j : TILE_RM;                                               \
                TILE_CALL(TILE, (q) + (size_t)r * (qs), qs, K + (size_t)j * ks, ks, 0, hd, nm, nr,                  \
                          b->S + (size_t)r * npad + j, npad, NULL);                                                 \
            }                                                                                                       \
        }
    if (a->k16) {
        for (int r = 0; r < nb; r++) quant_f16f(b->Q + (size_t)r * b->ys, 1, hd, b->Qf + (size_t)r * hd);
        KQ_TILES(x16t_f16x16, (const uint8_t *)b->Qf, 4 * (size_t)hd)
    } else if (a->g.kv == NN_KV_Q8_0) {
        uint8_t *q8 = (uint8_t *)b->Qf;         /* (34 bytes for 32 values: within a row's hd floats) */
        for (int r = 0; r < nb; r++) quant_q8_0(b->Q + (size_t)r * b->ys, 1, hd, q8 + (size_t)r * b->kh);
        if (nb == 1 && hd / QK8_0 <= Q8_ROW_MAX) q8r_q8_0(q8, hd / QK8_0, K, ks, b->vis0, b->S, NULL);
        else KQ_TILES(q8t_q8_0, q8, b->kh)
    } else if (LANE_REGS && !a->f16 && nb >= KQ_MIN_ROWS && hd % 64 && hd % 4 == 0)
        kq_f32(a, b);
    else
        for (int r = 0; r < nb; r++) {
            const int vis = ATTN_VIS(r);
            const float *q = b->Q + (size_t)r * b->ys;
            float *s = b->S + (size_t)r * npad;
            if (a->f16) {
                quant_f16f(q, 1, hd, b->Qf);
                for (int j = 0; j < vis; j++) s[j] = canon(dot_hf(b->Qf, K + (size_t)j * ks, hd));
            } else
                for (int j = 0; j < vis; j++)
                    s[j] = canon(dot_f32f(q, (const float *)(const void *)(K + (size_t)j * ks), hd));
        }
    #undef KQ_TILES
}
/* the softmax, row by row; p as V's type, unless fast: fa_values rounds p to halves itself */
static inline __attribute__((always_inline)) void attn_probs(const struct attn *a, const struct attn_block *b, int fast) {
    const struct nn_attn *g = &a->g;
    for (int r = 0; r < b->nb; r++) {
        const int vis = ATTN_VIS(r);
        const size_t c = ((size_t)(b->t0 + r) * g->nh + b->i) * g->npad;
        float *s = b->S + (size_t)r * g->npad;
        if (g->kq) __builtin_memcpy(g->kq + c, s, 4 * (size_t)vis);
        nn_softmax(s, vis, g->npad, g->scale);
        if (g->kp) __builtin_memcpy(g->kp + c, s, 4 * (size_t)vis);
        if (!fast && a->f16) quant_f16f(s, 1, vis, s);
    }
}
/* p 0 past each row's own positions, to the block's last row's (lim). A macro, as ATTN_VIS is: as an inline function it
 * gave attn_item other registers on x86-64. */
#define ATTN_MASK(lim)                                                                                              \
    for (int r = 0; r < nb; r++) {                                                                                  \
        const int vis = ATTN_VIS(r);                                                                                \
        __builtin_memset(b->S + (size_t)r * npad + vis, 0, 4 * (size_t)(lim - vis));                                \
    }
/* A = V · p: as tiles every row of the block over the positions its last row sees (lim), each row's p 0 past its own —
 * the same for every row on every build, whatever the tile's height */
static inline __attribute__((always_inline)) void attn_values(const struct attn *a, const struct attn_block *b) {
    const int hd = a->g.hd, npad = a->g.npad, nb = b->nb, ys = b->ys;
    const uint8_t *V = b->V;
    const size_t bs = b->bs;
    if (!a->v16) {
        for (int r = 0; r < nb; r++) {
            const float *p = b->S + (size_t)r * npad;
            if (a->f16) vt_f16(p, ATTN_VIS(r), npad, V, bs, hd, b->A + (size_t)r * ys);
            else vt_f32(p, ATTN_VIS(r), npad, V, bs, hd, b->A + (size_t)r * ys);
        }
        return;
    }
    const int lim = ATTN_VIS(nb - 1);
    ATTN_MASK(lim)
    for (int r = 0; r < nb; r += TILE_RN) {
        const int nr = nb - r < TILE_RN ? nb - r : TILE_RN;
        const uint8_t *p = (const uint8_t *)(b->S + (size_t)r * npad);
        for (int d = 0; d < hd; d += TILE_RM) {
            const int nm = hd - d < TILE_RM ? hd - d : TILE_RM;
            float *y = b->A + (size_t)r * ys + d;
            if (a->f16) TILE_CALL(x16v_f16x16, p, 4 * (size_t)npad, V + (size_t)d * NN_KV_BLOCK * 2,
                                  (size_t)NN_KV_BLOCK * 2, bs, lim, nm, nr, y, ys, NULL);
            else TILE_CALL(x16v_f32x16, p, 4 * (size_t)npad, V + (size_t)d * NN_KV_BLOCK * 4,
                           (size_t)NN_KV_BLOCK * 4, bs, lim, nm, nr, y, ys, NULL);
        }
    }
}
#if NN_FAST
#include "fast_attn.h"
#else   /* (no fast path: never taken) */
static inline int fa_takes(const struct attn *a, int nb) { (void)a; (void)nb; return 0; }
static inline void fa_scores(const struct attn *a, const struct attn_block *b) { (void)a; (void)b; }
static inline void fa_values(const struct attn *a, const struct attn_block *b) { (void)a; (void)b; }
#endif
/* with a window: the scores of the positions before a row's own become −∞, which the softmax makes 0 */
static inline __attribute__((always_inline)) void attn_cut(const struct attn *a, const struct attn_block *b, const int window) {
    if (!window) return;
    for (int r = 0; r < b->nb; r++)
        for (int j = 0; j < b->vis0 + r - a->g.window; j++) b->S[(size_t)r * a->g.npad + j] = -INFINITY;
}
/* An item: block t0 of rows of one head. skip: how many blocks of V the cache is taken to begin after (a's npad is
 * already shorter by as much: attn_item_window). With skip and window constants of 0, the plain item. */
static inline __attribute__((always_inline)) void attn_block_run(const struct attn *a, int c, int self, const int skip,
                                                                 const int window) {
    const struct nn_attn *g = &a->g;
    const int hd = g->hd, i = c % g->nh, kvh = i / g->group, t0 = (a->nblk - 1 - c / g->nh) * NN_ATTN_BLOCK;
    const size_t w = a->f16 ? 2 : 4;            /* (V's bytes a value) */
    const size_t kh = g->kv == NN_KV_Q8_0 ? (size_t)(hd / QK8_0) * Q8_0_BYTES : (size_t)hd * w;
    const size_t ks = kh * a->nkv, bs = (size_t)a->nkv * hd * NN_KV_BLOCK * w;
    float *S = g->S + (size_t)self * NN_ATTN_BLOCK * (g->npad + skip * NN_KV_BLOCK + hd);
    const struct attn_block b = {
        .i = i, .t0 = t0, .nb = g->n - t0 < NN_ATTN_BLOCK ? g->n - t0 : NN_ATTN_BLOCK,
        .vis0 = (a->vstep ? g->npos - g->n + t0 + 1 : g->npos) - skip * NN_KV_BLOCK, .ys = g->nh * hd,
        .kh = kh, .ks = ks, .bs = bs,
        .K = (const uint8_t *)g->Kc + kvh * kh + (size_t)skip * NN_KV_BLOCK * ks,
        .V = (const uint8_t *)g->Vc + (size_t)kvh * hd * NN_KV_BLOCK * w + skip * bs,
        .Q = g->Q + ((size_t)t0 * g->nh + i) * hd, .A = g->A + ((size_t)t0 * g->nh + i) * hd,
        .S = S, .Qf = S + (size_t)NN_ATTN_BLOCK * g->npad,
    };
    if (fa_takes(a, b.nb)) {
        fa_scores(a, &b);
        attn_cut(a, &b, window);
        attn_probs(a, &b, 1);
        fa_values(a, &b);
        return;
    }
    attn_scores(a, &b);
    attn_cut(a, &b, window);
    attn_probs(a, &b, 0);
    attn_values(a, &b);
}
static void attn_item(const struct attn *a, int c, int self) { attn_block_run(a, c, self, 0, 0); }
/* The same with a window (nn_attn's: a row sees its last `window` positions, itself among them). The whole blocks of V
 * before the window of the item's first row are left out: the cache is taken to begin after them, npad shorter by as
 * much — so which positions an item computes depends on the item, not on the build. (As with the mask: a V outside a
 * row's window that is not finite still makes the row NaN when its item computes that position.) */
static void attn_item_window(const struct attn *full, int c, int self) {
    const struct nn_attn *g = &full->g;
    const int vis = g->npos - g->n + (full->nblk - 1 - c / g->nh) * NN_ATTN_BLOCK + 1;   /* (the first row's positions) */
    const int skip = vis > g->window ? (vis - g->window) / NN_KV_BLOCK : 0;
    struct attn near = *full;
    near.g.npad -= skip * NN_KV_BLOCK;
    attn_block_run(&near, c, self, skip, 1);
}
#undef ATTN_VIS
#undef ATTN_MASK
static void attn_chunk(const void *ctx, int c, int self) {
    const struct attn *a = (const struct attn *)ctx;
    const int i0 = (int)((int64_t)a->items * c / a->nchunks), i1 = (int)((int64_t)a->items * (c + 1) / a->nchunks);
    if (a->g.window) for (int i = i0; i < i1; i++) attn_item_window(a, i, self);
    else for (int i = i0; i < i1; i++) attn_item(a, i, self);
}
void nn_attention(const struct nn_attn *g) {
    const int nblk = (g->n + NN_ATTN_BLOCK - 1) / NN_ATTN_BLOCK, items = nblk * g->nh;
    const struct attn a = {
        .g = *g, .f16 = g->kv != NN_KV_F32, .vstep = g->causal != 0, .nkv = g->nh / g->group,
        .k16 = g->kv == NN_KV_F16 && g->n >= 2 && g->npad % 4 == 0, .v16 = g->n >= 2 && g->hd % 4 == 0,
        .fast = !exact_only, .nblk = nblk, .items = items, .nchunks = items < 65535 ? items : 65535,
    };
    pool_run(attn_chunk, &a, a.nchunks);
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
 * 1 + (0.044715·f)·f), rounded to fp16 again; out may be x. The table is ggml's too (ggml_table_gelu_f16): every half h
 * → f32_to_f16(gelu_f32(f16_to_f32(h))), 65,536 of them (128 KB, static), filled once on the first call — the same
 * composition per value, so the same bits; the values rounded to halves 8 or 4 at a time (quant_f16), runs of values
 * over the pool (rows_par). */
static inline float gelu_f32(float f) {
    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f, GELU_COEF_A = 0.044715f;
    return 0.5f * f * (1.0f + tanhf(SQRT_2_OVER_PI * f * FMA(GELU_COEF_A * f, f, 1.0f)));
}
static uint16_t gelu_table[1 << 16];
static pthread_once_t gelu_once = PTHREAD_ONCE_INIT;
static void gelu_fill(void) {
    for (uint32_t h = 0; h < (1u << 16); h++) gelu_table[h] = f32_to_f16(gelu_f32(f16_to_f32((uint16_t)h)));
}
struct gelu_args { const float *x; float *out; };
static void gelu_range(const void *ctx, int i0, int i1) {
    const struct gelu_args *a = (const struct gelu_args *)ctx;
    uint16_t h[256];
    for (int i = i0; i < i1; i += 256) {
        const int n = i1 - i < 256 ? i1 - i : 256;
        quant_f16(a->x + i, 1, n, h);   /* (each value is read before its own out is written: out may be x) */
        for (int k = 0; k < n; k++) {
            const float v = a->x[i + k];
            a->out[i + k] = v <= -10.0f ? 0.0f : v >= 10.0f ? v : canon(f16_to_f32(gelu_table[h[k]]));
        }
    }
}
void nn_gelu(const float *x, int n, float *out) {
    pthread_once(&gelu_once, gelu_fill);
    const struct gelu_args a = { x, out };
    rows_par(gelu_range, &a, n, 1);
}

/* ── a gated delta net: the layers of Qwen3.5 that are not attention (plan 20.2) ─────────────────────────────────── */
#include "delta.h"

/* ── matmuls on whole numbers: 8-bit input codes, 2-, 4- and 8-bit weights (plan 8.7b) ─────────────────────────────── */
#include "codes.h"
