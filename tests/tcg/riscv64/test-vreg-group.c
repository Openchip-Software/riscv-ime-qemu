/*
 * Whole register moves and operations on full m8 register groups.
 *
 * vmv<nr>r.v copies nr * VLENB bytes, and with vl = VLMAX an m8 operation
 * writes 8 * VLENB bytes: 64 KiB at VLEN = 65536. Check that all of the
 * group is written, and that nothing beyond it is.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_BYTES 65536
#define FILL 0xa5

static uint8_t a[MAX_BYTES] __attribute__((aligned(8)));
static uint8_t b[MAX_BYTES] __attribute__((aligned(8)));
static uint8_t fill[MAX_BYTES] __attribute__((aligned(8)));
static uint8_t got[MAX_BYTES] __attribute__((aligned(8)));
static uint8_t want[MAX_BYTES] __attribute__((aligned(8)));
static unsigned long vlenb;

static int check(const char *insn, unsigned long vstart)
{
    unsigned long i;

    for (i = 0; i < 8 * vlenb; i++) {
        if (got[i] != want[i]) {
            printf("%s, vstart %lu: byte %lu (register %lu) is 0x%02x, "
                   "expected 0x%02x\n",
                   insn, vstart, i, i / vlenb, got[i], want[i]);
            return 1;
        }
    }
    return 0;
}

/* With SEW = 8, the first vstart bytes of the destination are kept. */
#define TEST_MOVE(NR, VSTART)                                             \
({                                                                        \
    unsigned long start = (VSTART), end;                                  \
    asm volatile("vl8re8.v v16, (%[a])\n"                                 \
                 "vl8re8.v v24, (%[f])\n"                                 \
                 "vsetvli t0, zero, e8, m8, ta, ma\n"                     \
                 "csrw vstart, %[start]\n"                                \
                 "vmv" #NR "r.v v24, v16\n"                               \
                 "csrr %[end], vstart\n"                                  \
                 "csrw vstart, zero\n"                                    \
                 "vs8r.v v24, (%[d])\n"                                   \
                 : [end] "=&r"(end)                                       \
                 : [a] "r"(a), [f] "r"(fill), [d] "r"(got),               \
                   [start] "r"(start)                                     \
                 : "t0", "memory");                                       \
    memset(want, FILL, sizeof(want));                                     \
    memcpy(want + start, a + start, NR * vlenb - start);                  \
    if (end != 0) {                                                       \
        printf("vmv" #NR "r.v: vstart is %lu after the move\n", end);     \
    }                                                                     \
    check("vmv" #NR "r.v", start) | (end != 0);                           \
})

/* INSN writes v24 from v8 (a), v16 (b) and %[x]; EXPR is element i. */
#define TEST_OP(SEW, INSN, EXPR)                                          \
({                                                                        \
    const uint##SEW##_t *pa = (const void *)a, *pb = (const void *)b;     \
    uint##SEW##_t *pw = (void *)want;                                     \
    uint64_t x = 0x123456789abcdef1ull;                                   \
    unsigned long i;                                                      \
    asm volatile("vl8re8.v v8, (%[a])\n"                                  \
                 "vl8re8.v v16, (%[b])\n"                                 \
                 "vl8re8.v v24, (%[f])\n"                                 \
                 "vsetvli t0, zero, e" #SEW ", m8, ta, ma\n"              \
                 INSN "\n"                                                \
                 "vs8r.v v24, (%[d])\n"                                   \
                 :                                                        \
                 : [a] "r"(a), [b] "r"(b), [f] "r"(fill), [d] "r"(got),   \
                   [x] "r"(x)                                             \
                 : "t0", "memory");                                       \
    for (i = 0; i < 8 * vlenb / sizeof(*pw); i++) {                       \
        pw[i] = (EXPR);                                                   \
    }                                                                     \
    (void)pa;                                                             \
    (void)pb;                                                             \
    check("e" #SEW " " INSN, 0);                                          \
})

#define TEST_OPS(SEW)                                                     \
    (TEST_OP(SEW, "vmv.v.v v24, v8", pa[i]) |                             \
     TEST_OP(SEW, "vmv.v.x v24, %[x]", x) |                               \
     TEST_OP(SEW, "vmv.v.i v24, 0", 0) |                                  \
     TEST_OP(SEW, "vmv.v.i v24, 5", 5) |                                  \
     TEST_OP(SEW, "vadd.vv v24, v8, v16", pa[i] + pb[i]) |                \
     TEST_OP(SEW, "vsub.vv v24, v8, v16", pa[i] - pb[i]) |                \
     TEST_OP(SEW, "vadd.vx v24, v8, %[x]", pa[i] + x) |                   \
     TEST_OP(SEW, "vrsub.vx v24, v8, %[x]", x - pa[i]) |                  \
     TEST_OP(SEW, "vxor.vi v24, v8, -1", ~pa[i]) |                        \
     TEST_OP(SEW, "vsll.vi v24, v8, 3", pa[i] << 3) |                     \
     TEST_OP(SEW, "vrgather.vi v24, v8, 3", pa[3]))

int main(void)
{
    unsigned long i;
    int err = 0;

    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    if (vlenb * 8 > MAX_BYTES) {
        printf("VLEN %lu is larger than this test supports\n", vlenb * 8);
        return 1;
    }
    for (i = 0; i < MAX_BYTES; i++) {
        a[i] = i * 7 + (i >> 8) + 1;
        b[i] = i * 13 + (i >> 7) + 5;
    }
    memset(fill, FILL, sizeof(fill));

    err |= TEST_MOVE(1, 0);
    err |= TEST_MOVE(2, 0);
    err |= TEST_MOVE(4, 0);
    err |= TEST_MOVE(8, 0);
    err |= TEST_MOVE(1, 3);
    err |= TEST_MOVE(2, 3);
    err |= TEST_MOVE(4, 3);
    err |= TEST_MOVE(8, 3);
    err |= TEST_MOVE(8, vlenb * 7 + 1);

    err |= TEST_OPS(8);
    err |= TEST_OPS(16);
    err |= TEST_OPS(32);
    err |= TEST_OPS(64);
    return err;
}
