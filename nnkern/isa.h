/* nnkern/isa.h — which of nnkern.h's instruction sets (NN_ISA_*) this CPU and its operating system offer (plan 7.5).
 * One rule, used twice: nnkern.c exports it as nn_isa_cpu(), and nnkern/build.sh compiles nnkern/isa_probe.c with it to
 * choose what to build for. A library that needs a set this answer lacks is refused at load (luamemo/nn/kernels.lua):
 * an instruction the CPU does not have kills the process (SIGILL), and the MCP server with it.
 *
 * x86-64: a set counts when the CPU reports every one of its features (cpuid) and, for AVX and AVX-512, the OS saves
 * their registers (XGETBV: XCR0's SSE and YMM bits; its opmask, ZMM_Hi256 and Hi16_ZMM bits). macOS enables the
 * AVX-512 state on a thread's first use only, so its XCR0 may not show it: AVX-512 then does not count and the build is
 * the AVX2 one — slower on such a Mac, never wrong.
 * arm64 (plan 7.7, 7.14): the dot product, half-precision arithmetic and the 8-bit matrix product as the OS reports
 * them — Linux's HWCAP_ASIMDDP, HWCAP_FPHP with HWCAP_ASIMDHP, and HWCAP2_I8MM (getauxval), macOS's
 * hw.optional.arm.FEAT_DotProd, FEAT_FP16 and FEAT_I8MM (sysctl; a macOS without those names, before 12, runs on Apple
 * silicon only, whose every CPU has the first two; the third counts only when reported).
 * Elsewhere (another OS, another architecture) 0: nnkern builds for the architecture's baseline.
 *
 * NN_BASELINE compiles a function for the architecture's baseline (x86-64, Armv8.0), whatever the build's flags: these
 * run before anything has said that the CPU can run the rest. */
#ifndef NNKERN_ISA_H
#define NNKERN_ISA_H
#include "nnkern.h"

#if defined(__x86_64__)
#include <cpuid.h>
#define NN_BASELINE __attribute__((target("arch=x86-64")))

NN_BASELINE static unsigned nn_isa_detect(void) {
    unsigned a, b, c, d, max, ext, xcr0 = 0, out = 0;
    if (!__get_cpuid(0, &max, &b, &c, &d) || max < 1) return 0;
    __cpuid(1, a, b, c, d);
    const unsigned c1 = c;
    unsigned b7 = 0, c7 = 0, a71 = 0, c81 = 0;
    if (max >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        b7 = b; c7 = c;
        if (a >= 1) { __cpuid_count(7, 1, a, b, c, d); a71 = a; }
    }
    if (__get_cpuid(0x80000000u, &ext, &b, &c, &d) && ext >= 0x80000001u) {
        __cpuid(0x80000001u, a, b, c, d);
        c81 = c;
    }
    if (c1 & (1u << 27)) {   /* OSXSAVE: the OS has enabled XGETBV */
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = lo;
    }
#define ALL(v, m) (((v) & (m)) == (m))
    /* v2: SSE3 (leaf 1 ecx 0), SSSE3 (9), CMPXCHG16B (13), SSE4.1 (19), SSE4.2 (20), POPCNT (23); LAHF/SAHF
     * (0x80000001 ecx 0) */
    const int v2 = ALL(c1, (1u << 0) | (1u << 9) | (1u << 13) | (1u << 19) | (1u << 20) | (1u << 23)) && (c81 & 1u);
    /* v3: FMA (leaf 1 ecx 12), MOVBE (22), XSAVE (26), OSXSAVE (27), AVX (28), F16C (29); BMI1 (leaf 7 ebx 3),
     * AVX2 (5), BMI2 (8); LZCNT (0x80000001 ecx 5); the OS saves SSE and YMM (XCR0 bits 1, 2) */
    const int v3 = v2 && ALL(c1, (1u << 12) | (1u << 22) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29))
                   && ALL(b7, (1u << 3) | (1u << 5) | (1u << 8)) && (c81 & (1u << 5)) && ALL(xcr0, 0x6u);
    /* v4: AVX512F (leaf 7 ebx 16), DQ (17), CD (28), BW (30), VL (31); the OS saves opmask, ZMM_Hi256, Hi16_ZMM (XCR0
     * bits 5, 6, 7) */
    const int v4 = v3 && ALL(b7, (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31)) && ALL(xcr0, 0xe0u);
#undef ALL
    if (v2) out |= NN_ISA_V2;
    if (v3) out |= NN_ISA_V3;
    if (v4) out |= NN_ISA_V4;
    if (v4 && (c7 & (1u << 11))) out |= NN_ISA_VNNI512;   /* AVX512_VNNI (leaf 7 ecx 11) */
    if (v3 && (a71 & (1u << 4))) out |= NN_ISA_AVXVNNI;   /* AVX-VNNI (leaf 7 subleaf 1 eax 4) */
    return out;
}
#elif defined(__aarch64__)
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#define NN_BASELINE __attribute__((target("arch=armv8-a")))

#if defined(__APPLE__)
NN_BASELINE static int nn_isa_sysctl(const char *name, int unknown) {
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, NULL, 0) != 0 ? unknown : v != 0;
}
#endif
NN_BASELINE static unsigned nn_isa_detect(void) {
#if defined(__linux__)
    const unsigned long c = getauxval(AT_HWCAP), c2 = getauxval(AT_HWCAP2), hp = (1ul << 9) | (1ul << 10);
    return ((c & (1ul << 20)) ? NN_ISA_DOTPROD : 0u)      /* HWCAP_ASIMDDP */
         | ((c & hp) == hp ? NN_ISA_FP16 : 0u)            /* HWCAP_FPHP, HWCAP_ASIMDHP: scalar and vector */
         | ((c2 & (1ul << 13)) ? NN_ISA_I8MM : 0u);       /* HWCAP2_I8MM */
#elif defined(__APPLE__)
    return (nn_isa_sysctl("hw.optional.arm.FEAT_DotProd", 1) ? NN_ISA_DOTPROD : 0u)
         | (nn_isa_sysctl("hw.optional.arm.FEAT_FP16", 1) ? NN_ISA_FP16 : 0u)
         | (nn_isa_sysctl("hw.optional.arm.FEAT_I8MM", 0) ? NN_ISA_I8MM : 0u);
#else
    return 0;
#endif
}
#else
#define NN_BASELINE
static unsigned nn_isa_detect(void) { return 0; }
#endif

#endif
