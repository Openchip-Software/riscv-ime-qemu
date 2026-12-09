/*
 * vlm.v and vsm.v with ceil(vl/8) above 255 bytes.
 *
 * Both instructions move ceil(vl/8) bytes. With e8/m8, vl = VLMAX = VLEN,
 * so the byte count is VLEN / 8. Run this test with VLEN >= 2048 to cover
 * a byte count of 256 or more.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_VLENB 8192

static uint8_t src[MAX_VLENB + 64];
static uint8_t dst[MAX_VLENB + 64];
static uint8_t zero[MAX_VLENB];

static unsigned long get_vlenb(void)
{
    unsigned long vlenb;

    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    return vlenb;
}

/* Load the mask with vlm.v, then store the whole register with vs1r.v. */
static int test_vlm(void)
{
    unsigned long vl, evl, i;

    memset(dst, 0x55, sizeof(dst));
    asm volatile("vl1re8.v v8, (%[z])\n"
                 "vsetvli %[vl], zero, e8, m8, ta, ma\n"
                 "vlm.v v8, (%[s])\n"
                 "vs1r.v v8, (%[d])\n"
                 : [vl] "=&r"(vl)
                 : [z] "r"(zero), [s] "r"(src), [d] "r"(dst)
                 : "memory", "v8", "v9", "v10", "v11", "v12", "v13",
                   "v14", "v15");
    evl = (vl + 7) / 8;
    for (i = 0; i < evl; i++) {
        if (dst[i] != src[i]) {
            printf("vlm.v: vl %lu, byte %lu is 0x%02x, expected 0x%02x\n",
                   vl, i, dst[i], src[i]);
            return 1;
        }
    }
    return 0;
}

/* Load the whole register with vl1re8.v, then store the mask with vsm.v. */
static int test_vsm(void)
{
    unsigned long vl, evl, i;

    memset(dst, 0x55, sizeof(dst));
    asm volatile("vl1re8.v v8, (%[s])\n"
                 "vsetvli %[vl], zero, e8, m8, ta, ma\n"
                 "vsm.v v8, (%[d])\n"
                 : [vl] "=&r"(vl)
                 : [s] "r"(src), [d] "r"(dst)
                 : "memory", "v8", "v9", "v10", "v11", "v12", "v13",
                   "v14", "v15");
    evl = (vl + 7) / 8;
    for (i = 0; i < evl; i++) {
        if (dst[i] != src[i]) {
            printf("vsm.v: vl %lu, byte %lu is 0x%02x, expected 0x%02x\n",
                   vl, i, dst[i], src[i]);
            return 1;
        }
    }
    /* vsm.v must not write past ceil(vl/8) bytes. */
    for (i = evl; i < evl + 64; i++) {
        if (dst[i] != 0x55) {
            printf("vsm.v: vl %lu, byte %lu past the end was written\n",
                   vl, i);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    unsigned long vlenb = get_vlenb();
    unsigned long i;
    int err = 0;

    if (vlenb > MAX_VLENB) {
        printf("VLEN %lu is larger than this test supports\n", vlenb * 8);
        return 1;
    }
    for (i = 0; i < sizeof(src); i++) {
        src[i] = i * 7 + 1;
    }
    err |= test_vlm();
    err |= test_vsm();
    return err;
}
