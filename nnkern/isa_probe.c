/* nnkern/isa_probe.c — prints the instruction sets this CPU and its OS offer, as nnkern/build.sh's --isa names
 * (nnkern.h's NN_ISA_*, by nnkern/isa.h's rule: the one nnkern.c exports as nn_isa_cpu). build.sh compiles it with no
 * target flags and runs it to choose what to build for. Prints a comma-separated list, empty when none (or an
 * architecture with no sets). */
#include <stdio.h>
#include "isa.h"

int main(void) {
    static const struct { unsigned bit; const char *name; } S[] = {
        { NN_ISA_V2, "v2" }, { NN_ISA_V3, "v3" }, { NN_ISA_V4, "v4" },
        { NN_ISA_VNNI512, "vnni512" }, { NN_ISA_AVXVNNI, "avxvnni" }, { NN_ISA_DOTPROD, "dotprod" },
        { NN_ISA_FP16, "fp16" }, { NN_ISA_I8MM, "i8mm" },
    };
    const unsigned have = nn_isa_detect();
    const char *sep = "";
    for (unsigned i = 0; i < sizeof S / sizeof S[0]; i++)
        if (have & S[i].bit) { printf("%s%s", sep, S[i].name); sep = ","; }
    printf("\n");
    return 0;
}
