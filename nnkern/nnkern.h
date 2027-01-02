/* nnkern.h — the functions nnkern.so exports (plan Phase 6.6): included by nnkern.c, whose definitions the compiler
 * checks against it, and by eval/nn/kern_check.c. luamemo/nn/kernels.lua's CDEF mirrors it by hand (ffi.cdef has no
 * preprocessor) and its load checks every name; a change here bumps NN_ABI and that copy with it. */
#ifndef NNKERN_H
#define NNKERN_H

#include <stdint.h>

#define NN_ABI 18   /* (18: nn_rope for nn_rope_norm, nn_silu, nn_gate, nn_conv, nn_delta_gates, nn_delta) */

/* No function here takes more than eight integer and pointer arguments, nor more than eight floats: on arm64 all of
 * them travel in registers. Further ones go on the stack, which Apple's arm64 packs by size where Linux's gives each 8
 * bytes. nn_attention, the only one that had more (15), gave wrong values and crashed on macOS arm64 alone, after its
 * first calls (CI, 2026-12-24) — likely LuaJIT's compiled FFI calls, which must lay those arguments out themselves: it
 * takes a struct. (x86-64 passes six in registers: nn_linear_*'s seventh is on the stack there, which works.) */

int nn_abi(void);

/* The instruction sets a build may use (plan 7.5): x86-64's levels as the psABI defines them, and the two VNNI sets
 * nnkern.c has code for; on arm64 (plan 7.7) the dot product, half-precision arithmetic and the 8-bit matrix product
 * (plan 7.14), over Armv8.0's NEON. nnkern/build.sh builds for those
 * this CPU offers (its --isa names in parentheses); nn_isa_built() says which the library was compiled for (from the
 * compiler's predefined macros), nn_isa_cpu() which this CPU and its OS offer (nnkern/isa.h). luamemo/nn/kernels.lua
 * refuses a library that needs one the CPU lacks: run, it would die of SIGILL. Both functions, and nn_abi, are compiled
 * for the baseline, so they run on any CPU of the architecture. Elsewhere both are 0 (the architecture's baseline). */
#define NN_ISA_V2 0x01u      /* (v2) SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, LAHF/SAHF */
#define NN_ISA_V3 0x02u      /* (v3) AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE, XSAVE; the OS saves YMM */
#define NN_ISA_V4 0x04u      /* (v4) AVX512F, AVX512BW, AVX512CD, AVX512DQ, AVX512VL; the OS saves ZMM, opmasks */
#define NN_ISA_VNNI512 0x08u /* (vnni512) AVX512_VNNI */
#define NN_ISA_AVXVNNI 0x10u /* (avxvnni) AVX-VNNI */
#define NN_ISA_DOTPROD 0x20u /* (dotprod) arm64: FEAT_DotProd (SDOT / UDOT), Armv8.2's optional, Armv8.4's own */
#define NN_ISA_FP16 0x40u    /* (fp16) arm64: FEAT_FP16 (arithmetic on halves), Armv8.2's optional */
#define NN_ISA_I8MM 0x80u    /* (i8mm) arm64: FEAT_I8MM (SMMLA), Armv8.2's optional, Armv8.6's own */
unsigned nn_isa_built(void);
unsigned nn_isa_cpu(void);

/* Which arithmetic nn_linear_q8_0 / _q5_0 / _q4_0 / _q4_0x8 / _iq4_nl / _iq4_nlx8 and nn_attention compute with (plan
 * 7.14, the owner's decision of 2026-12-26). Exact: llama.cpp's x86-64 bits, as every other function here that computes
 * something of llama.cpp's always gives them (nn_codes … nn_codes_row do not: codes.h) — on every build, and the only
 * answer of a build without the fast path. Fast, the default of an arm64 build with
 * both dotprod and fp16: sums made for that CPU (nnkern/fast_linear.h, fast_attn.h), the same numbers up to rounding —
 * as far from x86's as llama.cpp's own ARM build is — and still the same bits for any number of threads.
 * n ≥ 0: 1 asks for exact, 0 for fast, where the build has it; n < 0 asks. Returns 1 when exact is in force, else 0. */
int nn_exact(int n);

/* the thread pool (plan 7.3): n ≥ 1 computes with n threads (the caller's and n − 1 workers), n ≤ 0 asks; returns
 * the count in force. Any count gives the same bits. nn_threads_state is for the tests. */
int nn_threads(int n);
void nn_threads_state(int *running, int *sleeping);

/* scalar conversions, for kern_check (they keep a NaN's payload; Lua never calls them) */
uint16_t nn_f32_to_f16(float f);
float nn_f16_to_f32(uint16_t h);
uint16_t nn_f32_to_bf16(float f);

/* input rows → rows of an input type (f16f / bf16f: each value rounded to F16 / BF16, held as a float) */
void nn_quant_f16(const float *x, int rows, int n, uint16_t *out);
void nn_quant_bf16(const float *x, int rows, int n, uint16_t *out);
void nn_quant_f16f(const float *x, int rows, int n, float *out);
void nn_quant_bf16f(const float *x, int rows, int n, float *out);
void nn_quant_q8_0(const float *x, int rows, int n, uint8_t *out);
void nn_quant_q8_k(const float *x, int rows, int n, uint8_t *out);

/* out[r·d_out + j] = dot(input row r, weight row j) (+ bias[j]) */
void nn_linear_f32(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_f32x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_f16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_bf16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_f16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_bf16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q8_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q5_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_iq4_nl(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_iq4_nlx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q4_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q4_0x8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q2_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q2_kx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q3_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q4_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q4_kx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q5_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q6_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q2_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q3_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q4_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q5_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q6_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_iq4_xs(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_iq4_xst(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);

/* n values of a weight type → floats */
void nn_dequant_f16(const void *src, int n, float *out);
void nn_dequant_bf16(const void *src, int n, float *out);
void nn_dequant_q8_0(const void *src, int n, float *out);
void nn_dequant_q5_0(const void *src, int n, float *out);
void nn_dequant_iq4_nl(const void *src, int n, float *out);
void nn_dequant_q4_0(const void *src, int n, float *out);
void nn_dequant_q2_k(const void *src, int n, float *out);
void nn_dequant_q3_k(const void *src, int n, float *out);
void nn_dequant_q4_k(const void *src, int n, float *out);
void nn_dequant_q5_k(const void *src, int n, float *out);
void nn_dequant_q6_k(const void *src, int n, float *out);
void nn_dequant_iq4_xs(const void *src, int n, float *out);

/* the graph's other operations (ABI 7: rows, for a prompt's batch) */
void nn_rms_norm(const float *x, int rows, int n, float eps, const float *w, float *out);
void nn_rope_cache(int pos, int rows, float freq_base, int n_dims, float *cache);
/* in place on rows of heads heads of hd values, row r with cache row r: a head's first n_dims values turn in pairs,
 * neighbours (2i, 2i + 1) with halves = 0 (llama.cpp's NORM), (i, i + n_dims / 2) with halves ≠ 0 (its NEOX; its IMROPE
 * for text), the rest stay (ABI 18) */
void nn_rope(float *x, int rows, int heads, int hd, int n_dims, int halves, const float *cache);
/* rows of width floats, each run of n (a power of 2 dividing width) times the n × n Hadamard matrix / √n (ABI 14) */
void nn_fwht(float *x, int rows, int width, int n);
void nn_swiglu(const float *g, const float *u, int rows, int n, float *out);
void nn_silu(const float *x, int rows, int n, float *out);
void nn_add(float *x, const float *y, int n);
void nn_softmax(float *s, int n, int npad, float scale);
/* The cache (since ABI 10): Kc position by position, [positions][nh / group][hd] (llama.cpp's without flash
 * attention); Vc transposed in blocks of NN_KV_BLOCK positions, [blocks][nh / group · hd][NN_KV_BLOCK] — position j
 * of channel c at ((j / NN_KV_BLOCK) · (nh / group) · hd + c) · NN_KV_BLOCK + j % NN_KV_BLOCK, so V takes memory as
 * positions are used — written by nn_store_v. n rows, the last n of npos positions; causal ≠ 0: row t sees the first
 * npos − n + t + 1 of them (a language model's mask), causal = 0: every row sees all npos (BERT's, since ABI 12);
 * window > 0 (since ABI 17, with causal and without kq / kp): of those only the last `window` (0: all of them);
 * S: scratch, NN_ATTN_SLOTS slots (one per pool thread) of NN_ATTN_BLOCK · (npad + hd) floats; kq, kp: NULL or the
 * trace's scores / probabilities (ABI 7).
 * kv, the cache's kind (since ABI 14): K and V as floats; both as halves (llama.cpp's default); or K as nn_quant_q8_0's
 * blocks (34 bytes a 32 values, hd a multiple of 32) and V as halves (llama.cpp's type_k = Q8_0; a quantised V it
 * computes only with flash attention) */
#define NN_KV_F32 0
#define NN_KV_F16 1
#define NN_KV_Q8_0 2
#define NN_ATTN_SLOTS 64
#define NN_ATTN_BLOCK 16
#define NN_KV_BLOCK 256
struct nn_attn {
    const float *Q;
    const void *Kc, *Vc;
    float *S, *kq, *kp, *A;
    int kv, causal, window, n, nh, group, hd, npos, npad;
    float scale;
};
void nn_attention(const struct nn_attn *args);
/* rows of width floats (a position's every kv head) into V at positions pos …: value c of row r as channel c of
 * position pos + r, in the type of kind kv's V (since ABI 10) */
void nn_store_v(int kv, const float *x, int rows, int width, void *Vc, int pos);
void nn_layer_norm(const float *x, int n, float eps, const float *w, const float *b, float *out);
void nn_gelu(const float *x, int n, float *out);
void nn_scale(float *x, int n, float s);

/* A gated delta net (since ABI 18; nnkern/delta.h says what each computes). */
/* x = x · sigmoid(g), n values */
void nn_gate(float *x, const float *g, int n);
/* out[r][c] = Σ_j in[r + j][c] · w[j][c], j < taps: rows rows of width channels; in holds taps − 1 rows more, the ones
 * before the first */
void nn_conv(const float *in, int rows, int width, const float *w, int taps, float *out);
/* rows of heads values, in place: g = exp(softplus(g + dt) · a), b = sigmoid(b) */
void nn_delta_gates(float *g, float *b, int rows, int heads, const float *dt, const float *a);
/* S: the state, [heads][n][n], read and written. x: rows of kheads q, kheads k and heads v, each of n values; q and k are
 * scaled to length 1 in place (eps: the norm's); head h reads q and k h mod kheads. g, b: nn_delta_gates' rows. out: rows
 * of heads · n. */
struct nn_delta {
    float *S, *x;
    const float *g, *b;
    float *out;
    int rows, heads, kheads, n;
    float eps;
};
void nn_delta(const struct nn_delta *args);

/* A model whose matmuls work on whole numbers (since ABI 17; nnkern/codes.h has the layout of the weights): inputs are
 * rows of 8-bit codes, each row with the sum of its codes, weights 2-, 4- or 8-bit codes with one scale a row. */
/* rows of n floats → codes, code = x · inv rounded half to even and clipped to −128 … 127. Returns how many x were
 * NaN (their code: 127): a caller must not go on with any. */
int nn_codes(const float *x, int rows, int n, float inv, int8_t *q, int32_t *sum);
/* T[g + 128] · u and T[g + 128] · y → codes the same way: a gate's code g through a table of its 256 activations,
 * times the other branch's codes or floats */
int nn_codes_gate(const int8_t *g, const int8_t *u, const float *T, int rows, int n, int8_t *q, int32_t *sum);
int nn_codes_gatef(const int8_t *g, const float *y, const float *T, int rows, int n, int8_t *q, int32_t *sum);
/* n floats → 16-bit codes as two rows of n (high and low byte) and their sums; returns the step: NaN when an x is no
 * finite number, 1 when every |x| is below 32000 · 2^−126 (with codes of 0 in both cases) */
float nn_codes16(const float *x, int n, int8_t *q, int32_t *sum);
/* y = Σ codes · weights, times the weight row's m. round ≠ 0: y rounded and clipped to a code, at q (or NULL) and,
 * times f, at out (or NULL). round = 0: y · f at out. wide ≠ 0 (bits 2 and rows 2): the rows are nn_codes16's, one
 * output row, of 256 · high + low. */
struct nn_codes_linear {
    const int8_t *x;
    const int32_t *sum;
    const uint8_t *W;
    const float *m;
    int8_t *q;
    float *out;
    int bits, rows, d_in, d_out, round, wide;
    float f;
};
void nn_codes_linear(const struct nn_codes_linear *args);
/* one row of n weight codes as floats, code · scale into out (add ≠ 0: added to it); its groups of 4 bytes are stride
 * bytes apart (64 in a tile, 4 in a row on its own) */
void nn_codes_row(const uint8_t *W, int stride, int bits, int n, float scale, int add, float *out);

#endif
