/*
 * RISC-V Zvvm: vsetvli and vsetivli keep bs, altfmt_A and altfmt_B
 *
 * The IME fields bs, altfmt_A and altfmt_B of vtype are outside the
 * immediate of vsetvli and vsetivli.  Both instructions must retain them;
 * only vsetvl, which supplies a full vtype value, writes them.  Setting
 * vill clears them.
 *
 * All cases use lambda=2, which VLEN=256 supports at every SEW.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdint.h>
#include <stdio.h>

#define VILL        (1ull << 63)
#define LAMBDA2     (2ull << 60)
#define BS          (1ull << 59)
#define ALTFMT_A    (1ull << 58)
#define ALTFMT_B    (1ull << 57)
#define TA_MA       (3 << 6)
#define E8          (0 << 3)
#define E16         (1 << 3)
#define E32         (2 << 3)
#define E64         (3 << 3)
#define M1          0
#define M2          1
#define MF2         7

/* vwmmacc.vv v16, v8, v4 with vm=1: A in vs1=v8, B in vs2=v4 */
#define VWMMACC_V16_V8_V4   0xe6440857

/*
 * Write vtype with vsetvl, run insns, and return the resulting vtype.
 * This is a single asm statement, so that the compiler cannot place a
 * configuration instruction of its own in between.
 */
#define RUN(vtype, insns)                                           \
    ({                                                              \
        uint64_t vtype_ = (vtype);                                  \
        asm volatile("vsetvl t0, zero, %0\n\t"                      \
                     insns "\n\t"                                   \
                     "csrr %0, vtype"                               \
                     : "+r"(vtype_) : : "t0");                      \
        vtype_;                                                     \
    })

static int check(const char *what, uint64_t fields, uint64_t got,
                 uint64_t expect)
{
    if (got != expect) {
        printf("FAIL %s, fields 0x%016llx: vtype 0x%016llx, "
               "expected 0x%016llx\n", what, (unsigned long long)fields,
               (unsigned long long)got, (unsigned long long)expect);
        return 1;
    }
    return 0;
}

/* Every form of the two instructions, with the given bs and altfmt_A/B. */
static int test_keep(uint64_t fields)
{
    const uint64_t ime = LAMBDA2 | fields;
    const uint64_t start = ime | TA_MA | E32 | M1;
    int fail = 0;

    fail += check("vsetvl", fields, RUN(start, ""), start);

    fail += check("vsetvli, same vtype", fields,
                  RUN(start, "vsetvli t0, zero, e32, m1, ta, ma"), start);
    fail += check("vsetvli, AVL in a register", fields,
                  RUN(start, "li t0, 3\n\t"
                             "vsetvli t0, t0, e32, m1, ta, ma"), start);
    fail += check("vsetvli, keep vl", fields,
                  RUN(start, "vsetvli zero, zero, e32, m1, ta, ma"), start);
    fail += check("vsetvli, new SEW", fields,
                  RUN(start, "vsetvli t0, zero, e8, m1, ta, ma"),
                  ime | TA_MA | E8 | M1);
    fail += check("vsetvli, new SEW and LMUL", fields,
                  RUN(start, "vsetvli t0, zero, e16, mf2, ta, ma"),
                  ime | TA_MA | E16 | MF2);
    fail += check("vsetvli, new policy", fields,
                  RUN(start, "vsetvli t0, zero, e32, m1, tu, mu"),
                  ime | E32 | M1);

    fail += check("vsetivli, same vtype", fields,
                  RUN(start, "vsetivli t0, 4, e32, m1, ta, ma"), start);
    fail += check("vsetivli, new SEW and LMUL", fields,
                  RUN(start, "vsetivli t0, 4, e64, m2, ta, ma"),
                  ime | TA_MA | E64 | M2);

    fail += check("vsetvli, vsetivli, vsetvli", fields,
                  RUN(start, "vsetvli t0, zero, e8, m1, ta, ma\n\t"
                             "vsetivli t0, 4, e16, m1, ta, ma\n\t"
                             "vsetvli t0, zero, e32, m1, ta, ma"), start);
    return fail;
}

/* vsetvl still writes the fields, and vill clears them. */
static int test_clear(void)
{
    const uint64_t fields = BS | ALTFMT_A | ALTFMT_B;
    const uint64_t start = LAMBDA2 | fields | TA_MA | E32 | M1;
    uint64_t got;
    int fail = 0;

    got = RUN(start, "li t0, 0xd0\n\t"          /* e32, m1, ta, ma */
                     "vsetvl t0, zero, t0\n\t"
                     "vsetvli t0, zero, e32, m1, ta, ma");
    fail += check("vsetvl clears", fields,
                  got & (VILL | fields | 0xff), TA_MA | E32 | M1);

    /* vtypei = 0x20 has the reserved vsew encoding 4 */
    got = RUN(start, "vsetvli t0, zero, 0x20");
    fail += check("vsetvli sets vill", fields, got & (VILL | fields), VILL);
    got = RUN(start, "vsetivli t0, 4, 0x20");
    fail += check("vsetivli sets vill", fields, got & (VILL | fields), VILL);

    got = RUN(start, "vsetvli t0, zero, 0x20\n\t"
                     "vsetvli t0, zero, e32, m1, ta, ma");
    fail += check("vsetvli after vill", fields,
                  got & (VILL | fields | 0xff), TA_MA | E32 | M1);
    return fail;
}

/*
 * A multiply-accumulate must see the retained altfmt_A and altfmt_B.  With
 * SEW=32 and lambda=2, each C element is the sum of W * lambda = 4 products
 * of 16-bit inputs.  All elements of A are a, and all elements of B are b.
 * The fields are set first, and the inputs are then loaded at SEW=16.
 */
#define MACC(altfmt, a, b, c)                                       \
    asm volatile("vsetvl t0, zero, %1\n\t"                          \
                 "vsetvli t0, zero, e16, m1, ta, ma\n\t"            \
                 "vmv.v.i v8, " #a "\n\t"                           \
                 "vmv.v.i v4, " #b "\n\t"                           \
                 "vsetvli t0, zero, e32, m2, ta, ma\n\t"            \
                 "vmv.v.i v16, 0\n\t"                               \
                 "vsetvli t0, zero, e32, m1, ta, ma\n\t"            \
                 ".4byte %2\n\t"                                    \
                 "vs2r.v v16, (%0)"                                 \
                 : : "r"(c), "r"(LAMBDA2 | (altfmt) | E32 | M1),    \
                   "i"(VWMMACC_V16_V8_V4)                           \
                 : "t0", "memory", "v4", "v8", "v16", "v17")

static int check_macc(const char *what, const int32_t *c, int32_t expect)
{
    for (int i = 0; i < 16; i++) {
        if (c[i] != expect) {
            printf("FAIL %s: C[%d] = %d, expected %d\n", what, i, c[i],
                   expect);
            return 1;
        }
    }
    return 0;
}

static int test_macc(void)
{
    int32_t c[16];
    int fail = 0;

    MACC(0, -1, 1, c);
    fail += check_macc("vwmmacc.vv, signed A", c, 4 * -1);
    MACC(ALTFMT_A, -1, 1, c);
    fail += check_macc("vwmmacc.vv, unsigned A", c, 4 * 0xffff);
    MACC(ALTFMT_B, 1, -1, c);
    fail += check_macc("vwmmacc.vv, unsigned B", c, 4 * 0xffff);
    return fail;
}

int main(void)
{
    int fail = 0;

    fail += test_keep(0);
    fail += test_keep(BS);
    fail += test_keep(ALTFMT_A);
    fail += test_keep(ALTFMT_B);
    fail += test_keep(BS | ALTFMT_A | ALTFMT_B);
    fail += test_clear();
    fail += test_macc();

    if (fail) {
        printf("%d checks failed\n", fail);
        return 1;
    }
    return 0;
}
