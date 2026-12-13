/* nnkern.h — the functions nnkern.so exports (plan Phase 6.6): included by nnkern.c, whose definitions the compiler
 * checks against it, and by eval/nn/kern_check.c. luamemo/nn/kernels.lua's CDEF mirrors it by hand (ffi.cdef has no
 * preprocessor) and its load checks every name; a change here bumps NN_ABI and that copy with it. */
#ifndef NNKERN_H
#define NNKERN_H

#include <stdint.h>

#define NN_ABI 4

int nn_abi(void);

/* scalar conversions, for kern_check (they keep a NaN's payload; Lua never calls them) */
uint16_t nn_f32_to_f16(float f);
float nn_f16_to_f32(uint16_t h);
uint16_t nn_f32_to_bf16(float f);

/* input rows → rows of an input type */
void nn_quant_f16(const float *x, int rows, int n, uint16_t *out);
void nn_quant_bf16(const float *x, int rows, int n, uint16_t *out);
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
void nn_linear_q4_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q4_kx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q6_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q4_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
void nn_linear_q6_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);

/* n values of a weight type → floats */
void nn_dequant_f16(const void *src, int n, float *out);
void nn_dequant_bf16(const void *src, int n, float *out);
void nn_dequant_q8_0(const void *src, int n, float *out);
void nn_dequant_q5_0(const void *src, int n, float *out);
void nn_dequant_q4_k(const void *src, int n, float *out);
void nn_dequant_q6_k(const void *src, int n, float *out);

/* the graph's other operations */
void nn_rms_norm(const float *x, int n, float eps, const float *w, float *out);
void nn_rope_cache(int pos, float freq_base, int n_dims, float *cache);
void nn_rope_norm(float *x, int heads, int hd, const float *cache);
void nn_swiglu(const float *g, const float *u, int n, float *out);
void nn_softmax(float *s, int n, int npad, float scale);
void nn_dots_f32(const void *x, int n, int npad, const void *W, int stride, int nrows, float *out);
void nn_dots_f16(const void *x, int n, int npad, const void *W, int stride, int nrows, float *out);
void nn_layer_norm(const float *x, int n, float eps, const float *w, const float *b, float *out);
void nn_gelu(const float *x, int n, float *out);

#endif
