/*
 * RISC-V Zvvmm: illegal-instruction checks of the multiply-accumulates
 *
 * A multiply-accumulate must raise an illegal-instruction exception when
 * vstart is not zero, when the C group (vd) overlaps the A group (vs1) or
 * the B group (vs2), and, with vm=0, when vd, vs1 or vs2 overlaps v0.  When
 * VL is not a multiple of lambda * LMUL, the exception is raised at run
 * time and must report the PC of the multiply-accumulate.
 *
 * Each case runs the integer vqmmacc.vv and the FP vfqmmacc.vv, with vm=1
 * and with vm=0 (MXINT and MX), at SEW=32, LMUL=1 and lambda=2.  With
 * VLEN=256 the C group has 2 registers and A and B have 1 register each.
 *
 * With vm=0, only the widening forms with 4-bit or 8-bit inputs are
 * defined.  test_mx_forms() runs each input and accumulator format that is
 * legal with vm=1, and checks that vm=0 traps for all other forms.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ucontext.h>

/* funct6 vm vs2 vs1 funct3 vd OP-V */
#define MACC(f6, f3, vm, vs2, vs1, vd) \
    ((f6) << 26 | (vm) << 25 | (vs2) << 20 | (vs1) << 15 | \
     (f3) << 12 | (vd) << 7 | 0x57u)

#define F6_VQMMACC      0x3Au   /* funct3=000 */
#define F6_VFQMMACC     0x16u   /* funct3=001 */

/* The four instructions under test, with given vm, vs2, vs1 and vd. */
#define VQMMACC(vm, vs2, vs1, vd)   MACC(F6_VQMMACC, 0u, vm, vs2, vs1, vd)
#define VFQMMACC(vm, vs2, vs1, vd)  MACC(F6_VFQMMACC, 1u, vm, vs2, vs1, vd)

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

/* C=v16, A=v8, B=v4, with vm=1 and with vm=0 */
#define FORM(name, f6, f3)                                              \
    static void name(void)      { RUN(MACC(f6, f3, 1, 4, 8, 16)); }     \
    static void name##_mx(void) { RUN(MACC(f6, f3, 0, 4, 8, 16)); }

FORM(vwmmacc,   0x39u, 0u)
FORM(vqmmacc,   0x3Au, 0u)
FORM(v8wmmacc,  0x3Bu, 0u)
FORM(vfmmacc,   0x14u, 1u)
FORM(vfwmmacc,  0x15u, 1u)
FORM(vfqmmacc,  0x16u, 1u)
FORM(vf8wmmacc, 0x17u, 1u)

/*
 * The encoding maps of the IME spec: one bit per (altfmt_A, altfmt_B,
 * altfmt), numbered altfmt_A * 4 + altfmt_B * 2 + altfmt.  vm1 has the
 * forms to run with vm=1, mx the forms that are defined with vm=0.  With
 * vm=0 the integer instructions accumulate in an FP format; their inputs
 * are signed, and altfmt selects BF16.
 */
static const struct {
    const char *name;
    void (*run)(void);
    void (*run_mx)(void);
    int sew;
    uint8_t vm1, mx;
} forms[] = {
#define F(insn, sew, vm1, mx)  { #insn, insn, insn##_mx, sew, vm1, mx }
    F(vwmmacc,    8, 0x55, 0x00),   /* Int4 */
    F(vwmmacc,   16, 0xFF, 0x03),   /* Int8 -> FP16, BF16 */
    F(vwmmacc,   32, 0x55, 0x00),   /* Int16 */
    F(vwmmacc,   64, 0x55, 0x00),   /* Int32 */
    F(vqmmacc,   16, 0xFF, 0x03),   /* Int4 -> FP16, BF16 */
    F(vqmmacc,   32, 0x55, 0x01),   /* Int8 -> FP32 */
    F(vqmmacc,   64, 0x55, 0x00),   /* Int16 */
    F(v8wmmacc,  32, 0x55, 0x01),   /* Int4 -> FP32 */
    F(v8wmmacc,  64, 0x55, 0x01),   /* Int8 -> FP64 */
    F(vfmmacc,    8, 0xFF, 0x00),   /* OFP8 */
    F(vfmmacc,   16, 0xBD, 0x00),   /* FP16, BF16 */
    F(vfmmacc,   32, 0x01, 0x00),   /* FP32 */
    F(vfmmacc,   64, 0x01, 0x00),   /* FP64 */
    F(vfwmmacc,   8, 0x03, 0x03),   /* OFP4 -> OFP8 */
    F(vfwmmacc,  16, 0xFF, 0xFF),   /* OFP8 -> FP16, BF16 */
    F(vfwmmacc,  32, 0x55, 0x00),   /* FP16, BF16 -> FP32 */
    F(vfwmmacc,  64, 0x01, 0x00),   /* FP32 -> FP64 */
    F(vfqmmacc,  16, 0x03, 0x03),   /* OFP4 -> FP16, BF16 */
    F(vfqmmacc,  32, 0x55, 0x55),   /* OFP8 -> FP32 */
    F(vfqmmacc,  64, 0x55, 0x00),   /* FP16, BF16 -> FP64 */
    F(vf8wmmacc, 32, 0x01, 0x01),   /* OFP4 -> FP32 */
    F(vf8wmmacc, 64, 0x55, 0x55),   /* OFP8 -> FP64 */
#undef F
};

static int test_mx_forms(void)
{
    int fail = 0;

    for (int f = 0; f < sizeof(forms) / sizeof(forms[0]); f++) {
        /* bs is in bit 3 of i */
        for (int i = 0; i < 16; i++) {
            int fmt = 1 << (i & 7);
            char what[64];

            if (!(forms[f].vm1 & fmt)) {
                continue;
            }

            /* LMUL=1, lambda=2, VL=VLMAX */
            uint64_t vtype = (uint64_t)__builtin_ctz(forms[f].sew / 8) << 3
                           | (uint64_t)(i & 1) << 8
                           | (uint64_t)(i >> 1 & 1) << 57
                           | (uint64_t)(i >> 2 & 1) << 58
                           | (uint64_t)(i >> 3 & 1) << 59
                           | 2ull << 60;
            asm volatile("vsetvl zero, %0, %1" : : "r"(-1l), "r"(vtype));

            snprintf(what, sizeof(what), "%s e%d vtype 0x%lx vm=1",
                     forms[f].name, forms[f].sew, (unsigned long)vtype);
            forms[f].run();
            fail |= check(what, 0);

            what[strlen(what) - 1] = '0';
            forms[f].run_mx();
            fail |= check(what, !(forms[f].mx & fmt));
        }
    }
    return fail;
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
    RUN(VQMMACC(1, 4, 8, 16));
    RUN(VFQMMACC(1, 4, 8, 16));
    RUN(VQMMACC(0, 4, 8, 16));
    RUN(VFQMMACC(0, 4, 8, 16));
    RUN(VQMMACC(1, 18, 8, 16));
    RUN(VFQMMACC(0, 4, 18, 16));
    /* With vm=1, any operand may be v0. */
    RUN(VQMMACC(1, 0, 8, 16));
    RUN(VFQMMACC(1, 4, 0, 16));
    RUN(VQMMACC(1, 4, 8, 0));
    fail |= check("legal operands", 0);

    /* vstart != 0 */
    RUN_VSTART(VQMMACC(1, 4, 8, 16));
    RUN_VSTART(VFQMMACC(1, 4, 8, 16));
    RUN_VSTART(VQMMACC(0, 4, 8, 16));
    RUN_VSTART(VFQMMACC(0, 4, 8, 16));
    fail |= check("vstart != 0", 4);

    /* C overlaps A (vs1): A is the first or the second register of C. */
    RUN(VQMMACC(1, 4, 16, 16));
    RUN(VQMMACC(1, 4, 17, 16));
    RUN(VFQMMACC(1, 4, 17, 16));
    RUN(VQMMACC(0, 4, 17, 16));
    RUN(VFQMMACC(0, 4, 16, 16));
    fail |= check("C overlaps A", 5);

    /* C overlaps B (vs2). */
    RUN(VQMMACC(1, 16, 8, 16));
    RUN(VQMMACC(1, 17, 8, 16));
    RUN(VFQMMACC(1, 17, 8, 16));
    RUN(VQMMACC(0, 16, 8, 16));
    RUN(VFQMMACC(0, 17, 8, 16));
    fail |= check("C overlaps B", 5);

    /* vm=0: v0 holds the scales, so no operand may overlap it. */
    RUN(VQMMACC(0, 4, 8, 0));
    RUN(VFQMMACC(0, 4, 8, 0));
    RUN(VQMMACC(0, 4, 0, 16));
    RUN(VFQMMACC(0, 4, 0, 16));
    RUN(VQMMACC(0, 0, 8, 16));
    RUN(VFQMMACC(0, 0, 8, 16));
    fail |= check("vm=0 operand overlaps v0", 6);

    /*
     * VL = 3 is not a multiple of lambda * LMUL = 2: the helper traps and
     * must report the PC of the multiply-accumulate.
     */
    set_vtype(3);
    trap_pc = 0;
    RUN_AT(VQMMACC(1, 4, 8, 16));
    fail |= check("vqmmacc odd VL", 1);
    if (trap_pc != expected_pc) {
        printf("FAIL vqmmacc odd VL: trap PC 0x%lx, expected 0x%lx\n",
               (unsigned long)trap_pc, (unsigned long)expected_pc);
        fail = 1;
    }
    trap_pc = 0;
    RUN_AT(VFQMMACC(0, 4, 8, 16));
    fail |= check("vfqmmacc MX odd VL", 1);
    if (trap_pc != expected_pc) {
        printf("FAIL vfqmmacc MX odd VL: trap PC 0x%lx, expected 0x%lx\n",
               (unsigned long)trap_pc, (unsigned long)expected_pc);
        fail = 1;
    }
    resume_pc = 0;

    fail |= test_mx_forms();

    if (fail) {
        printf("FAILED\n");
        return 1;
    }
    printf("PASSED\n");
    return 0;
}
