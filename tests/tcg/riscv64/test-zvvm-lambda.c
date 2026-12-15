/*
 * RISC-V Zvvm: lambda selection by vsetvl, vsetvli and vsetivli
 *
 * Within the IME-legal (VLEN, SEW) domain, vtype.lambda[2:0] holds a
 * supported nonzero value after every configuration instruction:
 * - A request of 000 (the lambda bits of vsetvl rs2, and always for
 *   vsetvli and vsetivli) keeps the current lambda if it is supported for
 *   the new SEW, else selects the largest supported lambda.
 * - A nonzero request is kept if it is supported, else the largest
 *   supported lambda below it is selected, else the smallest supported.
 * After vill is set, lambda[2:0] reads 000.
 *
 * With VLEN=256 and every lambda enabled, EMUL_C = VLEN / (SEW * lambda^2)
 * must be in {1, 2, 4, 8, 16}, so the supported lambdas are:
 *   SEW=8: {2, 4}   SEW=16: {1, 2, 4}   SEW=32: {1, 2}   SEW=64: {1, 2}
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <ucontext.h>

#define VILL        (1ull << 63)
#define LAMBDA(enc) ((uint64_t)(enc) << 60)     /* vtype.lambda[2:0] */
#define E8          (0 << 3)
#define E16         (1 << 3)
#define E32         (2 << 3)
#define E64         (3 << 3)

/* vmmacc.vv v8, v14, v6 with vm=1 */
#define VMMACC_V8_V14_V6    0xe2670457u

static volatile int sigill_count;      /* written by the SIGILL handler */

static void sigill_handler(int sig, siginfo_t *si, void *uc_)
{
    ucontext_t *uc = uc_;

    sigill_count++;
    uc->uc_mcontext.__gregs[REG_PC] += 4;
}

static uint64_t read_vtype(void)
{
    uint64_t vtype;

    asm volatile("csrr %0, vtype" : "=r"(vtype));
    return vtype;
}

static uint64_t vsetvl(uint64_t avl, uint64_t vtype)
{
    uint64_t vl;

    asm volatile("vsetvl %0, %1, %2" : "=r"(vl) : "r"(avl), "r"(vtype));
    return read_vtype();
}

#define VSETVLI(avl, cfg)                                           \
    ({                                                              \
        uint64_t vl_;                                               \
        asm volatile("vsetvli %0, %1, " cfg                         \
                     : "=r"(vl_) : "r"((uint64_t)(avl)));           \
        read_vtype();                                               \
    })

#define VSETIVLI(cfg)                                               \
    ({                                                              \
        uint64_t vl_;                                               \
        asm volatile("vsetivli %0, 1, " cfg : "=r"(vl_));           \
        read_vtype();                                               \
    })

static int check(const char *what, uint64_t got, uint64_t expect)
{
    if (got != expect) {
        printf("FAIL %s: vtype 0x%016llx, expected 0x%016llx\n", what,
               (unsigned long long)got, (unsigned long long)expect);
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
    uint64_t vtype;
    int fail = 0;

    sigaction(SIGILL, &sa, NULL);

    /* An unconfigured vtype has no selected lambda. */
    vtype = read_vtype();
    if (vtype & VILL) {
        fail |= check("initial vtype", vtype, VILL);
    }

    /* A reserved vtype sets vill and clears lambda[2:0]. */
    fail |= check("vill", vsetvl(1, VILL | LAMBDA(2)), VILL);

    /* From 000, the largest supported lambda is selected: 2 for SEW=32. */
    fail |= check("vsetivli e32 after vill",
                  VSETIVLI("e32, m1, tu, mu"), LAMBDA(2) | E32);

    /* 2 is supported for SEW=8, so a 000 request keeps it. */
    fail |= check("vsetvl e8 rs2=0", vsetvl(1, E8), LAMBDA(2) | E8);
    fail |= check("vsetvli e16", VSETVLI(1, "e16, m1, tu, mu"),
                  LAMBDA(2) | E16);
    fail |= check("vsetvli e64", VSETVLI(1, "e64, m1, tu, mu"),
                  LAMBDA(2) | E64);

    /* A supported nonzero request is kept. */
    fail |= check("vsetvl e16 lambda=1", vsetvl(1, E16 | LAMBDA(1)),
                  LAMBDA(1) | E16);
    fail |= check("vsetvl e8 lambda=4", vsetvl(1, E8 | LAMBDA(3)),
                  LAMBDA(3) | E8);

    /*
     * An unsupported nonzero request selects the largest supported lambda
     * below it, else the smallest supported lambda.
     */
    fail |= check("vsetvl e8 lambda=1", vsetvl(1, E8 | LAMBDA(1)),
                  LAMBDA(2) | E8);
    fail |= check("vsetvl e8 lambda=64", vsetvl(1, E8 | LAMBDA(7)),
                  LAMBDA(3) | E8);
    fail |= check("vsetvl e16 lambda=8", vsetvl(1, E16 | LAMBDA(4)),
                  LAMBDA(3) | E16);
    fail |= check("vsetvl e64 lambda=4", vsetvl(1, E64 | LAMBDA(3)),
                  LAMBDA(2) | E64);

    /*
     * A SEW change that leaves the current lambda unsupported selects the
     * largest supported lambda for the new SEW.
     */
    vsetvl(1, E8 | LAMBDA(3));
    fail |= check("lambda=4, vsetivli e32",
                  VSETIVLI("e32, m1, tu, mu"), LAMBDA(2) | E32);
    vsetvl(1, E16 | LAMBDA(1));
    fail |= check("lambda=1, vsetvli e8", VSETVLI(1, "e8, m1, tu, mu"),
                  LAMBDA(3) | E8);
    fail |= check("lambda=4, vsetvl e16 rs2=0", vsetvl(1, E16),
                  LAMBDA(3) | E16);

    /*
     * vmmacc.vv uses the selected lambda: at SEW=64, LMUL=1 and lambda=2,
     * VL must be a multiple of lambda * LMUL = 2.
     */
    VSETIVLI("e32, m1, tu, mu");
    fail |= check("vsetvli e64 vl=1", VSETVLI(1, "e64, m1, tu, mu"),
                  LAMBDA(2) | E64);
    sigill_count = 0;
    asm volatile(".4byte %0" : : "i"(VMMACC_V8_V14_V6) : "memory");
    if (sigill_count != 1) {
        printf("FAIL vmmacc.vv at vl=1: no illegal-instruction trap\n");
        fail = 1;
    }
    VSETVLI(2, "e64, m1, tu, mu");
    sigill_count = 0;
    asm volatile(".4byte %0" : : "i"(VMMACC_V8_V14_V6) : "memory");
    if (sigill_count != 0) {
        printf("FAIL vmmacc.vv at vl=2: illegal-instruction trap\n");
        fail = 1;
    }

    if (!fail) {
        printf("PASS\n");
    }
    return fail;
}
