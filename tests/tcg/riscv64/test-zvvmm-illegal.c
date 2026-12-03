/*
 * RISC-V Zvvmm: illegal-instruction checks of the multiply-accumulates
 *
 * A multiply-accumulate must raise an illegal-instruction exception when
 * vstart is not zero, when the C group (vd) overlaps the A group (vs1) or
 * the B group (vs2), and, with vm=0, when vd, vs1 or vs2 overlaps v0.  When
 * VL is not a multiple of lambda * LMUL, the exception is raised at run
 * time and must report the PC of the multiply-accumulate.
 *
 * Each case runs the integer vwmmacc.vv and the FP vfwmmacc.vv, with vm=1
 * and with vm=0 (MXINT and MX), at SEW=32, LMUL=1 and lambda=2.  With
 * VLEN=256 the C group has 2 registers and A and B have 1 register each.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <ucontext.h>

/* funct6 vm vs2 vs1 funct3 vd OP-V */
#define MACC(f6, f3, vm, vs2, vs1, vd) \
    ((f6) << 26 | (vm) << 25 | (vs2) << 20 | (vs1) << 15 | \
     (f3) << 12 | (vd) << 7 | 0x57u)

#define F6_VWMMACC      0x39u   /* funct3=000 */
#define F6_VFWMMACC     0x15u   /* funct3=001 */

/* The four instructions under test, with given vm, vs2, vs1 and vd. */
#define VWMMACC(vm, vs2, vs1, vd)   MACC(F6_VWMMACC, 0u, vm, vs2, vs1, vd)
#define VFWMMACC(vm, vs2, vs1, vd)  MACC(F6_VFWMMACC, 1u, vm, vs2, vs1, vd)

static volatile int sigill_count;      /* written by the SIGILL handler */
static volatile uintptr_t trap_pc;     /* written by the SIGILL handler */
static uintptr_t expected_pc, resume_pc;

/*
 * Count the trap and record its PC.  When resume_pc is set, continue
 * there, so that a wrong trap PC cannot make the test loop; else skip the
 * 4-byte instruction.
 */
static void sigill_handler(int sig, siginfo_t *si, void *uc_)
{
    ucontext_t *uc = uc_;

    sigill_count++;
    trap_pc = uc->uc_mcontext.__gregs[REG_PC];
    if (resume_pc) {
        uc->uc_mcontext.__gregs[REG_PC] = resume_pc;
    } else {
        uc->uc_mcontext.__gregs[REG_PC] += 4;
    }
}

static uint64_t set_vtype(uint64_t avl)
{
    /* LMUL=1, SEW=32, lambda=2 */
    uint64_t vtype = 0 | 2 << 3 | 2ull << 60;
    uint64_t vl;

    asm volatile("vsetvl %0, %1, %2" : "=r"(vl) : "r"(avl), "r"(vtype));
    return vl;
}

#define RUN(insn)   asm volatile(".4byte %0" : : "i"(insn) : "memory")

#define RUN_VSTART(insn)                                            \
    asm volatile("csrwi vstart, 1\n\t"                              \
                 ".4byte %0\n\t"                                    \
                 "csrwi vstart, 0" : : "i"(insn) : "memory")

/*
 * Run insn after a store in the same translation block, so that the trap
 * PC is not the start of the block, and record its address.
 */
#define RUN_AT(insn)                                                \
    asm volatile("lla t0, 2f\n\t"                                   \
                 "sd t0, %1\n\t"                                    \
                 "lla t0, 1f\n\t"                                   \
                 "sd t0, %0\n"                                      \
                 "1:\t.4byte %2\n"                                  \
                 "2:"                                               \
                 : "=m"(expected_pc), "=m"(resume_pc)               \
                 : "i"(insn) : "t0", "memory")

static int check(const char *what, int expect)
{
    int got = sigill_count;

    sigill_count = 0;
    if (got != expect) {
        printf("FAIL %s: %d of %d trapped\n", what, got, expect);
        return 1;
    }
    return 0;
}

int main(void)
{
    struct sigaction sa = {
        .sa_sigaction = sigill_handler,
        .sa_flags = SA_SIGINFO,
    };
    int fail = 0;

    sigaction(SIGILL, &sa, NULL);
    set_vtype(-1);

    /* Legal: C=v16-v17, A=v8, B=v4, and A or B right after C. */
    RUN(VWMMACC(1, 4, 8, 16));
    RUN(VFWMMACC(1, 4, 8, 16));
    RUN(VWMMACC(0, 4, 8, 16));
    RUN(VFWMMACC(0, 4, 8, 16));
    RUN(VWMMACC(1, 18, 8, 16));
    RUN(VFWMMACC(0, 4, 18, 16));
    /* With vm=1, any operand may be v0. */
    RUN(VWMMACC(1, 0, 8, 16));
    RUN(VFWMMACC(1, 4, 0, 16));
    RUN(VWMMACC(1, 4, 8, 0));
    fail |= check("legal operands", 0);

    /* vstart != 0 */
    RUN_VSTART(VWMMACC(1, 4, 8, 16));
    RUN_VSTART(VFWMMACC(1, 4, 8, 16));
    RUN_VSTART(VWMMACC(0, 4, 8, 16));
    RUN_VSTART(VFWMMACC(0, 4, 8, 16));
    fail |= check("vstart != 0", 4);

    /* C overlaps A (vs1): A is the first or the second register of C. */
    RUN(VWMMACC(1, 4, 16, 16));
    RUN(VWMMACC(1, 4, 17, 16));
    RUN(VFWMMACC(1, 4, 17, 16));
    RUN(VWMMACC(0, 4, 17, 16));
    RUN(VFWMMACC(0, 4, 16, 16));
    fail |= check("C overlaps A", 5);

    /* C overlaps B (vs2). */
    RUN(VWMMACC(1, 16, 8, 16));
    RUN(VWMMACC(1, 17, 8, 16));
    RUN(VFWMMACC(1, 17, 8, 16));
    RUN(VWMMACC(0, 16, 8, 16));
    RUN(VFWMMACC(0, 17, 8, 16));
    fail |= check("C overlaps B", 5);

    /* vm=0: v0 holds the scales, so no operand may overlap it. */
    RUN(VWMMACC(0, 4, 8, 0));
    RUN(VFWMMACC(0, 4, 8, 0));
    RUN(VWMMACC(0, 4, 0, 16));
    RUN(VFWMMACC(0, 4, 0, 16));
    RUN(VWMMACC(0, 0, 8, 16));
    RUN(VFWMMACC(0, 0, 8, 16));
    fail |= check("vm=0 operand overlaps v0", 6);

    /*
     * VL = 3 is not a multiple of lambda * LMUL = 2: the helper traps and
     * must report the PC of the multiply-accumulate.
     */
    set_vtype(3);
    trap_pc = 0;
    RUN_AT(VWMMACC(1, 4, 8, 16));
    fail |= check("vwmmacc odd VL", 1);
    if (trap_pc != expected_pc) {
        printf("FAIL vwmmacc odd VL: trap PC 0x%lx, expected 0x%lx\n",
               (unsigned long)trap_pc, (unsigned long)expected_pc);
        fail = 1;
    }
    trap_pc = 0;
    RUN_AT(VFWMMACC(0, 4, 8, 16));
    fail |= check("vfwmmacc MX odd VL", 1);
    if (trap_pc != expected_pc) {
        printf("FAIL vfwmmacc MX odd VL: trap PC 0x%lx, expected 0x%lx\n",
               (unsigned long)trap_pc, (unsigned long)expected_pc);
        fail = 1;
    }
    resume_pc = 0;

    if (fail) {
        printf("FAILED\n");
        return 1;
    }
    printf("PASSED\n");
    return 0;
}
