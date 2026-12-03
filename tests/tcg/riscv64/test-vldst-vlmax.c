/*
 * Unit-stride and whole-register loads and stores of a full e8/m8 group.
 *
 * With e8/m8 and vl = VLMAX, vle8.v, vle8ff.v and vse8.v access VLEN
 * bytes, and so do vl8re8.v and vs8r.v. At VLEN = 65536 that is 2^16
 * elements, the largest VLMAX the vector spec allows. Each access is done
 * at a page-aligned address and at an unaligned one.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_BYTES 65536
#define OFFSET 100

static uint8_t src[MAX_BYTES + 4096] __attribute__((aligned(4096)));
static uint8_t dst[MAX_BYTES + 4096] __attribute__((aligned(4096)));

static int check(const char *insn, unsigned long off, unsigned long n,
                 const uint8_t *got, const uint8_t *want)
{
    unsigned long i;

    for (i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            printf("%s, offset %lu: byte %lu is 0x%02x, expected 0x%02x\n",
                   insn, off, i, got[i], want[i]);
            return 1;
        }
    }
    return 0;
}

static int test_vle8(unsigned long off)
{
    unsigned long vl;

    memset(dst, 0, sizeof(dst));
    asm volatile("vsetvli %[vl], zero, e8, m8, ta, ma\n"
                 "vle8.v v8, (%[s])\n"
                 "vs8r.v v8, (%[d])\n"
                 : [vl] "=&r"(vl)
                 : [s] "r"(src + off), [d] "r"(dst)
                 : "memory", "v8", "v9", "v10", "v11", "v12", "v13",
                   "v14", "v15");
    return check("vle8.v", off, vl, dst, src + off);
}

static int test_vle8ff(unsigned long off)
{
    unsigned long vlmax, vl;

    memset(dst, 0, sizeof(dst));
    asm volatile("vsetvli %[mx], zero, e8, m8, ta, ma\n"
                 "vle8ff.v v8, (%[s])\n"
                 "csrr %[vl], vl\n"
                 "vs8r.v v8, (%[d])\n"
                 : [mx] "=&r"(vlmax), [vl] "=&r"(vl)
                 : [s] "r"(src + off), [d] "r"(dst)
                 : "memory", "v8", "v9", "v10", "v11", "v12", "v13",
                   "v14", "v15");
    if (vl != vlmax) {
        printf("vle8ff.v, offset %lu: vl is %lu, expected %lu\n",
               off, vl, vlmax);
        return 1;
    }
    return check("vle8ff.v", off, vl, dst, src + off);
}

static int test_vse8(unsigned long off)
{
    unsigned long vl;

    memset(dst, 0, sizeof(dst));
    asm volatile("vl8re8.v v8, (%[s])\n"
                 "vsetvli %[vl], zero, e8, m8, ta, ma\n"
                 "vse8.v v8, (%[d])\n"
                 : [vl] "=&r"(vl)
                 : [s] "r"(src), [d] "r"(dst + off)
                 : "memory", "v8", "v9", "v10", "v11", "v12", "v13",
                   "v14", "v15");
    return check("vse8.v", off, vl, dst + off, src);
}

/* vl8re8.v and vs8r.v, both at the same offset. */
static int test_whole(unsigned long off, unsigned long n)
{
    memset(dst, 0, sizeof(dst));
    asm volatile("vl8re8.v v8, (%[s])\n"
                 "vs8r.v v8, (%[d])\n"
                 :
                 : [s] "r"(src + off), [d] "r"(dst + off)
                 : "memory", "v8", "v9", "v10", "v11", "v12", "v13",
                   "v14", "v15");
    return check("vl8re8.v/vs8r.v", off, n, dst + off, src + off);
}

int main(void)
{
    unsigned long vlenb, i;
    int err = 0;

    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    if (vlenb * 8 > MAX_BYTES) {
        printf("VLEN %lu is larger than this test supports\n", vlenb * 8);
        return 1;
    }
    for (i = 0; i < sizeof(src); i++) {
        src[i] = i * 7 + (i >> 8) + 1;
    }
    for (i = 0; i <= OFFSET; i += OFFSET) {
        err |= test_vle8(i);
        err |= test_vle8ff(i);
        err |= test_vse8(i);
        err |= test_whole(i, vlenb * 8);
    }
    return err;
}
