/* eval/nn/lin_types.h — every value type nnkern.c reads or writes and every nn_linear_* kernel, as data, and how K goes
 * into each kind of cache: what the dev checks that link no ggml share (arch_check.c, pool_check.c). test_nn_kernels
 * fails when nnkern.h exports a linear kernel that is not listed here. */
#ifndef EVAL_NN_LIN_TYPES_H
#define EVAL_NN_LIN_TYPES_H
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../nnkern/nnkern.h"

/* a type: its values a block, its bytes a block, and where a block's nscale fp16 scales (d, then dmin) are */
struct val_type { const char *name; int block, bytes, nscale, scale_off[2]; };
static const struct val_type VAL_TYPES[] = {
    { "f32", 1, 4, 0, { 0 } },         { "f16", 1, 2, 0, { 0 } },         { "bf16", 1, 2, 0, { 0 } },
    { "f16f", 1, 4, 0, { 0 } },        { "bf16f", 1, 4, 0, { 0 } },
    { "q8_0", 32, 34, 1, { 0 } },      { "q5_0", 32, 22, 1, { 0 } },
    { "iq4_nl", 32, 18, 1, { 0 } },    { "q4_0", 32, 18, 1, { 0 } },
    { "q2_k", 256, 84, 2, { 80, 82 } }, { "q3_k", 256, 110, 1, { 108 } },
    { "q4_k", 256, 144, 2, { 0, 2 } }, { "q5_k", 256, 176, 2, { 0, 2 } },
    { "q6_k", 256, 210, 1, { 208 } },  { "iq4_xs", 256, 136, 1, { 0 } },
    { "q8_k", 256, 292, 0, { 0 } },    /* (an input: its scale is a float) */
};

/* a linear kernel: its weights' type and its input's, the fewest rows the engine gives it, and what d_out is a
 * multiple of (8: rows repacked eight at a time) */
typedef void (*lin_fn)(const void *, int, int, const void *, int, const float *, float *);
struct lin_type { const char *name, *wtype, *vec; lin_fn fn; int min_rows, gran; };
static const struct lin_type LIN_TYPES[] = {
    { "f32", "f32", "f32", nn_linear_f32, 1, 1 },
    { "f16", "f16", "f16", nn_linear_f16, 1, 1 },
    { "bf16", "bf16", "bf16", nn_linear_bf16, 1, 1 },
    { "f32x16", "f32", "f32", nn_linear_f32x16, 2, 1 },
    { "f16x16", "f16", "f16f", nn_linear_f16x16, 2, 1 },
    { "bf16x16", "bf16", "bf16f", nn_linear_bf16x16, 2, 1 },
    { "q8_0", "q8_0", "q8_0", nn_linear_q8_0, 1, 1 },
    { "q5_0", "q5_0", "q8_0", nn_linear_q5_0, 1, 1 },
    { "iq4_nl", "iq4_nl", "q8_0", nn_linear_iq4_nl, 1, 1 },
    { "iq4_nlx8", "iq4_nl", "q8_0", nn_linear_iq4_nlx8, 1, 8 },
    { "q4_0", "q4_0", "q8_0", nn_linear_q4_0, 1, 1 },
    { "q4_0x8", "q4_0", "q8_0", nn_linear_q4_0x8, 1, 8 },
    { "q4_k", "q4_k", "q8_k", nn_linear_q4_k, 1, 1 },
    { "q4_kx8", "q4_k", "q8_k", nn_linear_q4_kx8, 1, 8 },
    { "q2_k", "q2_k", "q8_k", nn_linear_q2_k, 1, 1 },
    { "q2_kx8", "q2_k", "q8_k", nn_linear_q2_kx8, 1, 8 },
    { "q3_k", "q3_k", "q8_k", nn_linear_q3_k, 1, 1 },
    { "q5_k", "q5_k", "q8_k", nn_linear_q5_k, 1, 1 },
    { "q6_k", "q6_k", "q8_k", nn_linear_q6_k, 1, 1 },
    { "q2_kt", "q2_k", "q8_k", nn_linear_q2_kt, 8, 1 },
    { "q3_kt", "q3_k", "q8_k", nn_linear_q3_kt, 8, 1 },
    { "q4_kt", "q4_k", "q8_k", nn_linear_q4_kt, 8, 1 },
    { "q5_kt", "q5_k", "q8_k", nn_linear_q5_kt, 8, 1 },
    { "q6_kt", "q6_k", "q8_k", nn_linear_q6_kt, 8, 1 },
    { "iq4_xs", "iq4_xs", "q8_k", nn_linear_iq4_xs, 1, 1 },
    { "iq4_xst", "iq4_xs", "q8_k", nn_linear_iq4_xst, 8, 1 },
};
#define N_LIN_TYPES (int)(sizeof LIN_TYPES / sizeof LIN_TYPES[0])

/* by name; a name that is not listed ends the program */
static inline const struct val_type *val_type(const char *name) {
    for (size_t i = 0; i < sizeof VAL_TYPES / sizeof VAL_TYPES[0]; i++)
        if (!strcmp(VAL_TYPES[i].name, name)) return &VAL_TYPES[i];
    fprintf(stderr, "lin_types.h: no value type %s\n", name);
    exit(2);
}
static inline const struct lin_type *lin_type(const char *name) {
    for (int i = 0; i < N_LIN_TYPES; i++)
        if (!strcmp(LIN_TYPES[i].name, name)) return &LIN_TYPES[i];
    fprintf(stderr, "lin_types.h: no linear kernel %s\n", name);
    exit(2);
}
/* the bytes of n values (whole blocks) of a type */
static inline size_t val_bytes(const char *name, size_t n) {
    const struct val_type *t = val_type(name);
    return n / (size_t)t->block * (size_t)t->bytes;
}
/* K of npos positions of width values as a cache of this kind (NN_KV_*) holds it, at Kc */
static inline void store_k(int kind, const float *k, int npos, int width, void *Kc) {
    switch (kind) {
    case NN_KV_F32: memcpy(Kc, k, (size_t)npos * width * 4); return;
    case NN_KV_F16: nn_quant_f16(k, npos, width, Kc); return;
    case NN_KV_Q8_0: nn_quant_q8_0(k, npos, width, Kc); return;
    }
    fprintf(stderr, "lin_types.h: no kind of cache %d\n", kind);
    exit(2);
}
#endif
