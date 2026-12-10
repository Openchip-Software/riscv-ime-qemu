/*
 * RISC-V Zvvmm MX (E8M0-microscaled) Unit Test
 *
 * Validates E8M0-microscaled FP MACC (vm=0 of vfmmacc/vfwmmacc/vfqwmmacc)
 * and MXINT FP-accumulator MACC (vm=0 of vwmmacc/vqwmmacc = vfwimmacc/
 * vfqwimmacc) for all valid (SEW, lambda, LMUL) combinations.
 * Pass "mxint" as the only argument to run just the MXINT tests.
 *
 * Register allocation: v0=scale, v8=A(vs2), v16=B(vs1), v24=C(vd).
 * vm=0 in instruction encoding; v0 holds M×R 16-bit scale pairs.
 *
 * Copyright (c) 2026 VRULL GmbH
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <unistd.h>
#include <setjmp.h>
#include <signal.h>

/* --------------------------------------------------------------------
 * Instruction encodings: vs2=v8, vs1=v16, vd=v24, vm=0
 * ------------------------------------------------------------------ */

/* MX FP MACC (vm=0 of vfmmacc/vfwmmacc/vfqwmmacc, funct3=001) */
#define INSN_VFMMACC_VV_MX    0x50881C57u  /* funct6=010100 */
#define INSN_VFWMMACC_VV_MX   0x54881C57u  /* funct6=010101 */
#define INSN_VFQWMMACC_VV_MX  0x58881C57u  /* funct6=010110 */

/* MXINT (vm=0 of vwmmacc/vqwmmacc/v8wmmacc, funct3=000) */
#define INSN_VWMMACC_VV_MX    0xE4880C57u  /* funct6=111001 */
#define INSN_VQWMMACC_VV_MX   0xE8880C57u  /* funct6=111010 */
#define INSN_V8WMMACC_VV_MX   0xEC880C57u  /* funct6=111011 */

/* MX FP (vm=0 of vf8wmmacc, funct3=001) */
#define INSN_VF8WMMACC_VV_MX  0x5C881C57u  /* funct6=010111 */

/* Tile load/store for v8, v16, v24 (a0=base, a1=stride in elements) */
#define INSN_VMTL_V8   (4u << 26 | 1u << 25 | 11u << 20 | 10u << 15 | \
                         7u << 12 |  8u <<  7 | 0x07u)
#define INSN_VMTL_V16  (4u << 26 | 1u << 25 | 11u << 20 | 10u << 15 | \
                         7u << 12 | 16u <<  7 | 0x07u)
#define INSN_VMTL_V24  (4u << 26 | 1u << 25 | 11u << 20 | 10u << 15 | \
                         7u << 12 | 24u <<  7 | 0x07u)
#define INSN_VMTS_V24  (4u << 26 | 1u << 25 | 11u << 20 | 10u << 15 | \
                         7u << 12 | 24u <<  7 | 0x27u)

/* vxor.vv v24, v24, v24 — zero accumulator */
#define INSN_VXOR_V24  0x2F8C0C57u

/* vle16.v v0, (a0) — load scale pairs into v0 */
#define INSN_VLE16_V0  0x02055007u

/* --------------------------------------------------------------------
 * Inline-asm helpers
 * ------------------------------------------------------------------ */

#define DO_TILE(insn, base_ptr, stride_val) do {                    \
    register void *_b asm("a0") = (void *)(uintptr_t)(base_ptr);   \
    register uint64_t _s asm("a1") = (uint64_t)(stride_val);       \
    asm volatile(".4byte %[i]"                                      \
                 : : [i] "i"(insn), "r"(_b), "r"(_s) : "memory");  \
} while (0)

#define DO_MACC(insn) \
    asm volatile(".4byte %[i]" : : [i] "i"(insn) : "memory")

#define DO_VXOR_V24() \
    asm volatile(".4byte %[i]" : : [i] "i"(INSN_VXOR_V24) : "memory")

/* Per-instruction emit stubs (keep DO_MACC argument as a literal constant) */
typedef void (*emit_fn)(void);
static void emit_vfmmacc_mx(void)  { DO_MACC(INSN_VFMMACC_VV_MX); }
static void emit_vfwmmacc_mx(void) { DO_MACC(INSN_VFWMMACC_VV_MX); }
static void emit_vfqwmmacc_mx(void){ DO_MACC(INSN_VFQWMMACC_VV_MX); }
static void emit_vwmmacc_mx(void)  { DO_MACC(INSN_VWMMACC_VV_MX); }
static void emit_vqwmmacc_mx(void) { DO_MACC(INSN_VQWMMACC_VV_MX); }
static void emit_vf8wmmacc_mx(void){ DO_MACC(INSN_VF8WMMACC_VV_MX); }
static void emit_v8wmmacc_mx(void) { DO_MACC(INSN_V8WMMACC_VV_MX); }

/*
 * SIGILL from the MACC under test.  Only the emit() call runs with
 * trap_armed set; an illegal instruction anywhere else is a test bug and
 * aborts the program.
 */
static sigjmp_buf trap_env;
static volatile sig_atomic_t trap_armed;

static void sigill_handler(int sig)
{
    if (!trap_armed) {
        static const char msg[] = "unexpected SIGILL outside the MACC\n";
        write(2, msg, sizeof(msg) - 1);
        _exit(2);
    }
    trap_armed = 0;
    siglongjmp(trap_env, 1);
}

/* Run emit(); return 1 if it raised an illegal-instruction exception. */
static int emit_traps(emit_fn emit)
{
    if (sigsetjmp(trap_env, 1)) {
        return 1;
    }
    trap_armed = 1;
    emit();
    trap_armed = 0;
    return 0;
}

/* Set vtype using vsetvl with explicit AVL.
 * For MX mode, avl = R * k_eff  so that N = vl/k_eff = R = scale columns. */
static inline uint64_t set_macc_vtype(int sew_bytes, int lmul, int lambda,
                                      int altfmt, int altfmt_a, int altfmt_b,
                                      uint64_t avl)
{
    uint64_t vtype = (uint64_t)__builtin_ctz(lmul)
                   | ((uint64_t)__builtin_ctz(sew_bytes) << 3)
                   | ((uint64_t)altfmt   << 8)
                   | ((uint64_t)altfmt_a << 58)
                   | ((uint64_t)altfmt_b << 57)
                   | ((uint64_t)(__builtin_ctz(lambda) + 1) << 60);
    uint64_t vl;
    asm volatile("vsetvl %0, %1, %2" : "=r"(vl) : "r"(avl), "r"(vtype));
    return vl;
}

/* Load n uint16_t values from buf into v0 (using vsetvl + vle16) */
static void load_scale_v0(const uint16_t *buf, uint64_t vlenb)
{
    /* n_scale_pairs = M * R = (VLENB/SEW/lambda) * (lambda*SEW_bits/16)
     * = VLENB / 2  (always, regardless of SEW/lambda) */
    uint64_t n = vlenb / 2;
    /* Set vtype: SEW=16, LMUL=1 */
    uint64_t vtype16 = (1u << 3); /* VSEW=001=16-bit, VLMUL=000=1 */
    uint64_t vl;
    register const uint16_t *addr asm("a0") = buf;
    asm volatile("vsetvl %0, %1, %2" : "=r"(vl) : "r"(n), "r"(vtype16));
    asm volatile(".4byte %[i]" : : [i] "i"(INSN_VLE16_V0), "r"(addr)
                 : "v0", "memory");
}

/* --------------------------------------------------------------------
 * Element accessors
 * ------------------------------------------------------------------ */

static uint64_t read_elem(const void *buf, int idx, int esz)
{
    switch (esz) {
    case 1: return ((const uint8_t  *)buf)[idx];
    case 2: return ((const uint16_t *)buf)[idx];
    case 4: return ((const uint32_t *)buf)[idx];
    case 8: return ((const uint64_t *)buf)[idx];
    }
    __builtin_unreachable();
}

static void write_elem(void *buf, int idx, int esz, uint64_t val)
{
    switch (esz) {
    case 1: ((uint8_t  *)buf)[idx] = (uint8_t)val;  break;
    case 2: ((uint16_t *)buf)[idx] = (uint16_t)val;  break;
    case 4: ((uint32_t *)buf)[idx] = (uint32_t)val;  break;
    case 8: ((uint64_t *)buf)[idx] = val;             break;
    }
}

/* --------------------------------------------------------------------
 * FP format conversion helpers
 * ------------------------------------------------------------------ */

static uint32_t f32_to_bits(float f)   { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bits_to_f32(uint32_t u)   { float f;    memcpy(&f, &u, 4); return f; }
static uint64_t f64_to_bits(double d)  { uint64_t u; memcpy(&u, &d, 8); return u; }
static double bits_to_f64(uint64_t u)  { double d;   memcpy(&d, &u, 8); return d; }

static float f16_to_float(uint16_t h)
{
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    if (exp == 0) { exp = mant ? (exp = 0, mant <<= 1, exp + 127 - 15) : 0; }
    else if (exp == 0x1f) { exp = 0xff; }
    else { exp += 127 - 15; }
    return bits_to_f32((sign << 31) | (exp << 23) | (mant << 13));
}
static uint16_t float_to_f16(float f)
{
    uint32_t b = f32_to_bits(f);
    uint32_t sign = b >> 31; int32_t exp = ((b >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x3ff;
    if (exp <= 0) return (uint16_t)(sign << 15);
    if (exp >= 0x1f) return (uint16_t)((sign << 15) | (0x1f << 10));
    return (uint16_t)((sign << 15) | (exp << 10) | mant);
}
static float bf16_to_float(uint16_t b) { return bits_to_f32((uint32_t)b << 16); }
static uint16_t float_to_bf16(float f) { return (uint16_t)(f32_to_bits(f) >> 16); }

static uint8_t float_to_e4m3(float f)
{
    uint32_t b = f32_to_bits(f);
    uint32_t sign = b >> 31; int32_t exp = ((b >> 23) & 0xff) - 127 + 7;
    uint32_t mant = (b >> 20) & 0x7;
    if (exp <= 0) return (uint8_t)(sign << 7);
    if (exp >= 0xf) return (uint8_t)((sign << 7) | (0xe << 3) | 0x7);
    return (uint8_t)((sign << 7) | (exp << 3) | mant);
}

/* E8M0: 8-bit biased exponent (bias=127), no sign, no mantissa.
 * Value = 2^(e8m0 - 127). e8m0=0xFF → NaN (not used in tests).
 * e8m0=0x7F → 2^0 = 1.0, e8m0=0x80 → 2.0, e8m0=0x7E → 0.5.
 */
static double e8m0_to_double(uint8_t e8m0)
{
    /* 2^(e8m0 - 127) using f32 bit trick: exponent field = e8m0 */
    uint32_t bits = (e8m0 == 0) ? 0x00400000u : ((uint32_t)e8m0 << 23);
    return (double)bits_to_f32(bits);
}

/* Convert integer value to raw FP encoding for accumulator format.
 * accum_sew: bytes (2=f16/bf16, 4=f32, 8=f64), altfmt selects bf16 for sew=2 */
static uint64_t int_to_accum_raw(double d, int accum_sew, int altfmt)
{
    switch (accum_sew) {
    /* E5M2 is the high byte of F16, for a value that E5M2 represents. */
    case 1: return altfmt ? float_to_f16((float)d) >> 8
                          : float_to_e4m3((float)d);
    case 2: return altfmt ? float_to_bf16((float)d) : float_to_f16((float)d);
    case 4: return f32_to_bits((float)d);
    case 8: return f64_to_bits(d);
    }
    return 0;
}

/* Convert raw accumulator encoding to double */
static double accum_raw_to_double(uint64_t raw, int accum_sew, int altfmt)
{
    switch (accum_sew) {
    case 2: return altfmt ? (double)bf16_to_float((uint16_t)raw)
                          : (double)f16_to_float((uint16_t)raw);
    case 4: return (double)bits_to_f32((uint32_t)raw);
    case 8: return bits_to_f64(raw);
    }
    return 0.0;
}

/* ====================================================================
 * MX FP MACC test helper
 *
 * Uses uniform input values for all A, B elements: 1.0, or +0 when
 * zero_inputs is set.
 * IP[i][j] = K (in FP accumulator type), or 0.
 * scale[i][j] = scale_combined = e8m0_A × e8m0_B.
 * C_out[i][j] = scale * IP + C_init[i][j].
 * ==================================================================== */

static int test_mx_fmmacc_in(int accum_sew,  /* 2=f16/bf16, 4=f32, 8=f64 */
                             int input_sew,  /* input element size in bytes */
                             int widening,   /* 1=same, 2=widen, 4=qwiden */
                             int lmul, int lambda, uint64_t vlenb,
                             int altfmt, int altfmt_a, int altfmt_b,
                             uint8_t scale_a_e8m0, uint8_t scale_b_e8m0,
                             int zero_inputs,
                             emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);

    /* Valid only when lmul == mul_c: ensures VMTS covers the full tile. */
    if (lmul != mul_c || M < widening) {
        return 0;
    }

    int K = lambda * widening * lmul;          /* k_eff */
    int R = lambda * accum_sew / 2;            /* N scale cols per output row */
    /* avl = R * K = vlenb * widening / 2 (always, when lmul == mul_c) */
    uint64_t avl    = (uint64_t)vlenb * widening / 2;
    uint64_t max_vl = (uint64_t)vlenb * lmul / accum_sew;

    /* For widening > 1, avl may exceed max_vl; skip those configs. */
    if (avl > max_vl) {
        return 0;
    }

    int N_active = R;               /* one MX call produces M × R outputs */
    int a_ld = lambda * lmul;       /* = M (since lmul == mul_c) */
    int b_ld = a_ld;
    int c_ld = lambda * lmul;       /* = M */
    int c_nelem = M * M;            /* full row-major C tile */

    int input_mu = vlenb / (input_sew * lambda);

    uint8_t *A_buf  = calloc(input_mu * a_ld, input_sew);
    uint8_t *B_buf  = calloc(input_mu * b_ld, input_sew);
    uint8_t *C_dst  = calloc(c_nelem, accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    /* Fill A with 1.0 in input format (calloc leaves +0) */
    if (!zero_inputs) {
        uint64_t one_raw;
        if (input_sew == 1)      one_raw = float_to_e4m3(1.0f);
        else if (input_sew == 2 && altfmt_a)
                                  one_raw = float_to_bf16(1.0f);
        else if (input_sew == 2)  one_raw = float_to_f16(1.0f);
        else if (input_sew == 4)  one_raw = f32_to_bits(1.0f);
        else                      one_raw = f64_to_bits(1.0);
        for (int idx = 0; idx < input_mu * a_ld; idx++) {
            write_elem(A_buf, idx, input_sew, one_raw);
        }
    }

    /* Fill B with 1.0 in input format (calloc leaves +0) */
    if (!zero_inputs) {
        uint64_t one_raw;
        if (input_sew == 1)      one_raw = float_to_e4m3(1.0f);
        else if (input_sew == 2 && altfmt_b)
                                  one_raw = float_to_bf16(1.0f);
        else if (input_sew == 2)  one_raw = float_to_f16(1.0f);
        else if (input_sew == 4)  one_raw = f32_to_bits(1.0f);
        else                      one_raw = f64_to_bits(1.0);
        for (int idx = 0; idx < input_mu * b_ld; idx++) {
            write_elem(B_buf, idx, input_sew, one_raw);
        }
    }

    /* Fill scale pairs: sp[k] = (scale_b_e8m0 << 8) | scale_a_e8m0 */
    uint16_t sp = ((uint16_t)scale_b_e8m0 << 8) | scale_a_e8m0;
    for (int i = 0; i < (int)(vlenb / 2); i++) {
        scale_buf[i] = sp;
    }

    /* Load scale pairs into v0 (uses its own vtype/VL). */
    load_scale_v0(scale_buf, vlenb);

    /* Max VL for tile loads and accumulator zeroing. */
    set_macc_vtype(accum_sew, lmul, lambda, altfmt, altfmt_a, altfmt_b, max_vl);

    DO_TILE(INSN_VMTL_V8,  A_buf, (uint64_t)a_ld);
    DO_TILE(INSN_VMTL_V16, B_buf, (uint64_t)b_ld);
    DO_VXOR_V24();

    /* MX instruction: VL = avl = R * K so that N = R output columns. */
    set_macc_vtype(accum_sew, lmul, lambda, altfmt, altfmt_a, altfmt_b, avl);
    emit();

    /* VMTS: VL = c_nelem = M * M (full row-major C tile). */
    set_macc_vtype(accum_sew, lmul, lambda, altfmt, altfmt_a, altfmt_b,
                   (uint64_t)c_nelem);
    DO_TILE(INSN_VMTS_V24, C_dst, (uint64_t)c_ld);

    /* Reference: scale_combined * K for each active (i,j) */
    double sc_combined = e8m0_to_double(scale_a_e8m0) *
                         e8m0_to_double(scale_b_e8m0);

    int fail = 0;
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N_active; col++) {
            double expected_d = zero_inputs ? 0.0 : sc_combined * K;
            uint64_t expected = int_to_accum_raw(expected_d, accum_sew, altfmt);
            int flat = row * M + col;
            uint64_t got = read_elem(C_dst, flat, accum_sew);
            if (got != expected) {
                printf("FAIL %s lmul=%d lam=%d: C[%d][%d] "
                       "got 0x%lx exp 0x%lx (ref=%.6g)\n",
                       label, lmul, lambda, row, col,
                       (unsigned long)got, (unsigned long)expected, expected_d);
                fail = 1;
            }
        }
    }

    free(A_buf); free(B_buf); free(C_dst); free(scale_buf);
    return fail;
}

static int test_mx_fmmacc(int accum_sew, int input_sew, int widening,
                          int lmul, int lambda, uint64_t vlenb,
                          int altfmt, int altfmt_a, int altfmt_b,
                          uint8_t scale_a_e8m0, uint8_t scale_b_e8m0,
                          emit_fn emit, const char *label)
{
    return test_mx_fmmacc_in(accum_sew, input_sew, widening, lmul, lambda,
                             vlenb, altfmt, altfmt_a, altfmt_b,
                             scale_a_e8m0, scale_b_e8m0, 0, emit, label);
}

/* ====================================================================
 * MXINT test helper
 *
 * Uses integer inputs: A[i][k] = a_val (signed/unsigned), B[k][j] = b_val.
 * IP_int[i][j] = K * a_val * b_val (integer).
 * C_out[i][j] = scale_combined * (double)IP_int  (in FP accumulator).
 * ==================================================================== */

static int test_mxint(int accum_sew,  /* 2=f16/bf16, 4=f32, 8=f64 */
                      int input_sew,  /* integer input element size in bytes */
                      int widening,   /* 2 or 4 */
                      int lmul, int lambda, uint64_t vlenb,
                      int altfmt,     /* 0=f16/f32/f64, 1=bf16 */
                      int a_val, int b_val,          /* signed input values */
                      uint8_t scale_a_e8m0, uint8_t scale_b_e8m0,
                      emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);

    if (lmul != mul_c || M < widening) {
        return 0;
    }

    int K = lambda * widening * lmul;
    int R = lambda * accum_sew / 2;
    uint64_t avl    = (uint64_t)vlenb * widening / 2;
    uint64_t max_vl = (uint64_t)vlenb * lmul / accum_sew;

    if (avl > max_vl) {
        return 0;
    }

    int N_active = R;
    int a_ld = lambda * lmul;
    int b_ld = a_ld;
    int c_ld = lambda * lmul;   /* = M */
    int c_nelem = M * M;            /* full row-major C tile */

    int input_mu = vlenb / (input_sew * lambda);

    uint8_t *A_buf  = calloc(input_mu * a_ld, input_sew);
    uint8_t *B_buf  = calloc(input_mu * b_ld, input_sew);
    uint8_t *C_dst  = calloc(c_nelem, accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    /* Fill A with a_val (truncated to input_sew bytes) */
    for (int idx = 0; idx < input_mu * a_ld; idx++) {
        write_elem(A_buf, idx, input_sew, (uint64_t)(int64_t)a_val);
    }
    /* Fill B with b_val */
    for (int idx = 0; idx < input_mu * b_ld; idx++) {
        write_elem(B_buf, idx, input_sew, (uint64_t)(int64_t)b_val);
    }

    /* Fill scale pairs */
    uint16_t sp = ((uint16_t)scale_b_e8m0 << 8) | scale_a_e8m0;
    for (int i = 0; i < (int)(vlenb / 2); i++) {
        scale_buf[i] = sp;
    }

    load_scale_v0(scale_buf, vlenb);

    set_macc_vtype(accum_sew, lmul, lambda, altfmt, 0, 0, max_vl);

    DO_TILE(INSN_VMTL_V8,  A_buf, (uint64_t)a_ld);
    DO_TILE(INSN_VMTL_V16, B_buf, (uint64_t)b_ld);
    DO_VXOR_V24();

    set_macc_vtype(accum_sew, lmul, lambda, altfmt, 0, 0, avl);
    emit();

    /* VMTS: VL = c_nelem = M * M (full row-major C tile). */
    set_macc_vtype(accum_sew, lmul, lambda, altfmt, 0, 0, (uint64_t)c_nelem);
    DO_TILE(INSN_VMTS_V24, C_dst, (uint64_t)c_ld);

    /* Reference: scale_combined * (a_val * b_val * K), signed inputs */
    double sc_combined = e8m0_to_double(scale_a_e8m0) *
                         e8m0_to_double(scale_b_e8m0);
    double ip_d = (double)a_val * (double)b_val * K;
    double expected_d = sc_combined * ip_d;

    int fail = 0;
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N_active; col++) {
            uint64_t expected = int_to_accum_raw(expected_d, accum_sew, altfmt);
            int flat = row * M + col;
            uint64_t got = read_elem(C_dst, flat, accum_sew);
            if (got != expected) {
                printf("FAIL %s lmul=%d lam=%d: "
                       "C[%d][%d] got 0x%lx exp 0x%lx (ref=%.6g)\n",
                       label, lmul, lambda,
                       row, col,
                       (unsigned long)got, (unsigned long)expected, expected_d);
                fail = 1;
            }
        }
    }

    free(A_buf); free(B_buf); free(C_dst); free(scale_buf);
    return fail;
}

/* ====================================================================
 * Main: iterate over (lambda, lmul) combinations
 * ==================================================================== */

/* set_macc_vtype with bs=1 (block size 16) */
static inline uint64_t set_macc_vtype_bs16(int sew_bytes, int lmul, int lambda,
                                           int altfmt, int altfmt_a, int altfmt_b,
                                           uint64_t avl)
{
    uint64_t vtype = (uint64_t)__builtin_ctz(lmul)
                   | ((uint64_t)__builtin_ctz(sew_bytes) << 3)
                   | ((uint64_t)altfmt   << 8)
                   | (1ULL << 59)  /* bs=1: block_size=16 */
                   | ((uint64_t)altfmt_a << 58)
                   | ((uint64_t)altfmt_b << 57)
                   | ((uint64_t)(__builtin_ctz(lambda) + 1) << 60);
    uint64_t vl;
    asm volatile("vsetvl %0, %1, %2" : "=r"(vl) : "r"(avl), "r"(vtype));
    return vl;
}

/* ====================================================================
 * BS=16 MX FP test: same as test_mx_fmmacc but with bs=1.
 * Reference splits inner product into 16-element blocks.
 * ==================================================================== */

static int test_mx_fmmacc_bs16(int accum_sew, int input_sew, int widening,
                                int lmul, int lambda, uint64_t vlenb,
                                int altfmt, int altfmt_a, int altfmt_b,
                                uint8_t scale_a_e8m0, uint8_t scale_b_e8m0,
                                emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);

    if (lmul != mul_c || M < widening) {
        return 0;
    }

    /* BS=16 legality: W × LMUL ≤ SEW, with SEW in bits */
    if (widening * lmul > accum_sew * 8) {
        return 0;
    }

    int K = lambda * widening * lmul;
    int R = lambda * accum_sew / 2;
    int block_size = 16;
    int S = (K + block_size - 1) / block_size;

    if (S < 2) {
        return 0;  /* Only test when we actually have >1 block */
    }

    uint64_t avl    = (uint64_t)vlenb * widening / 2;
    uint64_t max_vl = (uint64_t)vlenb * lmul / accum_sew;

    if (avl > max_vl) {
        return 0;
    }

    int N_active = R;
    int a_ld = lambda * lmul;
    int b_ld = a_ld;
    int c_ld = lambda * lmul;
    int c_nelem = M * M;            /* full row-major C tile */

    int input_mu = vlenb / (input_sew * lambda);

    uint8_t *A_buf   = calloc(input_mu * a_ld, input_sew);
    uint8_t *B_buf   = calloc(input_mu * b_ld, input_sew);
    uint8_t *C_dst   = calloc(c_nelem, accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    /* Fill A, B with FP 1.0 at input_sew.
     * E4M3: 1.0 = 0x38, E5M2: 1.0 = 0x3C, F16: 1.0 = 0x3C00 */
    if (input_sew == 1) {
        uint8_t fp_one_a = altfmt_a ? 0x3C : 0x38;
        uint8_t fp_one_b = altfmt_b ? 0x3C : 0x38;
        memset(A_buf, fp_one_a, input_mu * a_ld);
        memset(B_buf, fp_one_b, input_mu * b_ld);
    } else {
        uint16_t fp16_one = altfmt_a ? 0x3F80 : 0x3C00; /* bf16/f16 1.0 */
        for (int idx = 0; idx < input_mu * a_ld; idx++)
            write_elem(A_buf, idx, 2, fp16_one);
        fp16_one = altfmt_b ? 0x3F80 : 0x3C00;
        for (int idx = 0; idx < input_mu * b_ld; idx++)
            write_elem(B_buf, idx, 2, fp16_one);
    }

    /* Spec separate-pair MX layout: pair_A at v0[i*R+s] (low byte = scale_A),
     * pair_B at v0[j*R+s] (high byte = scale_B).  All scales uniform here, so
     * (scale_b<<8 | scale_a) at every (i*R+s) and (j*R+s) is layout-agnostic. */
    for (int i = 0; i < M; i++) {
        for (int s = 0; s < S; s++) {
            int idx = i * R + s;
            if (idx < (int)(vlenb / 2)) {
                scale_buf[idx] = (uint16_t)scale_b_e8m0 << 8
                               | (uint16_t)scale_a_e8m0;
            }
        }
    }
    for (int j = 0; j < N_active; j++) {
        for (int s = 0; s < S; s++) {
            int idx = j * R + s;
            if (idx < (int)(vlenb / 2)) {
                scale_buf[idx] = (uint16_t)scale_b_e8m0 << 8
                               | (uint16_t)scale_a_e8m0;
            }
        }
    }

    /*
     * Load tiles with BS=16 vtype at the accumulator SEW: max_vl counts
     * SEW-wide slots, and each slot holds W input elements.
     */
    set_macc_vtype_bs16(accum_sew, lmul, lambda, altfmt, altfmt_a, altfmt_b,
                        max_vl);
    DO_TILE(INSN_VMTL_V16, A_buf, (uint64_t)a_ld);
    DO_TILE(INSN_VMTL_V8,  B_buf, (uint64_t)b_ld);

    /* Load scales into v0 */
    load_scale_v0(scale_buf, vlenb);

    /* Set accum vtype with bs=1 and execute */
    set_macc_vtype_bs16(accum_sew, lmul, lambda, altfmt, altfmt_a, altfmt_b,
                        avl);
    DO_VXOR_V24();
    if (emit_traps(emit)) {
        printf("FAIL %s e%d->e%d m%d l%d: raised illegal instruction\n",
               label, input_sew * 8, accum_sew * 8, lmul, lambda);
        free(A_buf); free(B_buf); free(C_dst); free(scale_buf);
        return 1;
    }

    /* Store C: VL = M * M (full row-major C tile). */
    set_macc_vtype_bs16(accum_sew, lmul, lambda, altfmt, altfmt_a, altfmt_b,
                        (uint64_t)c_nelem);
    DO_TILE(INSN_VMTS_V24, C_dst, (uint64_t)c_ld);

    /* Reference: with all-1.0 inputs and scale_a*scale_b from e8m0,
     * each block of 16 contributes: scale * 16 * 1.0 * 1.0.
     * Total = S * scale * 16 = K * scale. */
    double scale_a = ldexp(1.0, (int)scale_a_e8m0 - 127);
    double scale_b = ldexp(1.0, (int)scale_b_e8m0 - 127);
    double scale_val = scale_a * scale_b;
    double ref_acc = (double)K * scale_val;

    uint64_t expected = int_to_accum_raw(ref_acc, accum_sew, altfmt);

    int fail = 0;
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N_active; col++) {
            int flat = row * M + col;
            uint64_t got = read_elem(C_dst, flat, accum_sew);
            if (got != expected) {
                printf("FAIL %s e%d->e%d m%d l%d S=%d: C[%d][%d] "
                       "got 0x%lx exp 0x%lx (ref=%.6g)\n",
                       label, input_sew*8, accum_sew*8, lmul, lambda, S,
                       row, col,
                       (unsigned long)got, (unsigned long)expected, ref_acc);
                fail = 1;
            }
        }
    }

    free(A_buf); free(B_buf); free(C_dst); free(scale_buf);
    return fail;
}

/* BS=16 MXINT test */
static int test_mxint_bs16(int accum_sew, int input_sew, int widening,
                            int lmul, int lambda, uint64_t vlenb,
                            int altfmt, int a_val, int b_val,
                            uint8_t scale_a_e8m0, uint8_t scale_b_e8m0,
                            emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);

    if (lmul != mul_c || M < widening) {
        return 0;
    }

    if (widening * lmul > accum_sew * 8) {
        return 0;
    }

    int K = lambda * widening * lmul;
    int R = lambda * accum_sew / 2;
    int block_size = 16;
    int S = (K + block_size - 1) / block_size;

    if (S < 2) {
        return 0;
    }

    uint64_t avl    = (uint64_t)vlenb * widening / 2;
    uint64_t max_vl = (uint64_t)vlenb * lmul / accum_sew;

    if (avl > max_vl) {
        return 0;
    }

    int N_active = R;
    int a_ld = lambda * lmul;
    int b_ld = a_ld;
    int c_ld = lambda * lmul;
    int c_nelem = M * M;            /* full row-major C tile */

    int input_mu = vlenb / (input_sew * lambda);

    uint8_t *A_buf = calloc(input_mu * a_ld, input_sew);
    uint8_t *B_buf = calloc(input_mu * b_ld, input_sew);
    uint8_t *C_dst = calloc(c_nelem, accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    /* Fill A with a_val, B with b_val */
    for (int idx = 0; idx < input_mu * a_ld; idx++) {
        write_elem(A_buf, idx, input_sew, (uint64_t)(int64_t)a_val);
    }
    for (int idx = 0; idx < input_mu * b_ld; idx++) {
        write_elem(B_buf, idx, input_sew, (uint64_t)(int64_t)b_val);
    }

    /* Fill scale pairs: S per (i,j) at v0[i*R + j*S + s] */
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < R; j++) {
            for (int s = 0; s < S; s++) {
                int idx = i * R + j * S + s;
                if (idx < (int)(vlenb / 2)) {
                    scale_buf[idx] = (uint16_t)scale_b_e8m0 << 8
                                   | (uint16_t)scale_a_e8m0;
                }
            }
        }
    }

    /* Load tiles with BS=16 vtype at the accumulator SEW (see above). */
    set_macc_vtype_bs16(accum_sew, lmul, lambda, altfmt, 0, 0, max_vl);
    DO_TILE(INSN_VMTL_V16, A_buf, (uint64_t)a_ld);
    DO_TILE(INSN_VMTL_V8,  B_buf, (uint64_t)b_ld);

    load_scale_v0(scale_buf, vlenb);

    set_macc_vtype_bs16(accum_sew, lmul, lambda, altfmt, 0, 0, avl);
    DO_VXOR_V24();
    if (emit_traps(emit)) {
        printf("FAIL %s e%d->e%d m%d l%d: raised illegal instruction\n",
               label, input_sew * 8, accum_sew * 8, lmul, lambda);
        free(A_buf); free(B_buf); free(C_dst); free(scale_buf);
        return 1;
    }

    /* Store C: VL = M * M (full row-major C tile). */
    set_macc_vtype_bs16(accum_sew, lmul, lambda, altfmt, 0, 0,
                        (uint64_t)c_nelem);
    DO_TILE(INSN_VMTS_V24, C_dst, (uint64_t)c_ld);

    /* Reference: each block of 16 gives ip = 16 * a_val * b_val,
     * then scale * ip accumulated over S blocks.
     * Total = S * scale * 16 * a_val * b_val = K * scale * a_val * b_val */
    double scale_a = ldexp(1.0, (int)scale_a_e8m0 - 127);
    double scale_b = ldexp(1.0, (int)scale_b_e8m0 - 127);
    double scale_val = scale_a * scale_b;
    double ref_acc = (double)K * (double)a_val * (double)b_val * scale_val;

    uint64_t expected = int_to_accum_raw(ref_acc, accum_sew, altfmt);

    int fail = 0;
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N_active; col++) {
            int flat = row * M + col;
            uint64_t got = read_elem(C_dst, flat, accum_sew);
            if (got != expected) {
                printf("FAIL %s e%d->e%d m%d l%d S=%d: C[%d][%d] "
                       "got 0x%lx exp 0x%lx (ref=%.6g)\n",
                       label, input_sew*8, accum_sew*8, lmul, lambda, S,
                       row, col,
                       (unsigned long)got, (unsigned long)expected, ref_acc);
                fail = 1;
            }
        }
    }

    free(A_buf); free(B_buf); free(C_dst); free(scale_buf);
    return fail;
}

/* ====================================================================
 * A/B register layout test (W > 1, LMUL > 1)
 *
 * Spec: each register of an A or B group holds LAMBDA × W consecutive
 * K elements of every row; X[r][k] is in register k / (LAMBDA × W).
 * vmtl.v at SEW places a row-major X[M][K] buffer exactly that way.
 *
 * Inputs growing along K and a different scale per 32-element block expose
 * any helper that maps K to other register elements: products land in
 * the wrong block and get the wrong scale.  Periodic data can hide this.
 *
 *   X[r][k] = (k / 16 + r % 2) % 5   (same buffer for A and B)
 *   scale_s = 2^(s % 8)              (block s = k / block_size)
 *   C[i][j] = sum_s scale_s × sum_{k in s} X[i][k] × X[j][k]
 *
 * The block-size 16 cases take lambda from VLEN, so K grows with VLEN, up
 * to 512.  The data stays in range for every K: X fits E2M1 (0 to 4) and
 * INT4.  With F32 and F64 accumulators every partial sum is an integer
 * below 2^24 in any order of summation, so C is exact.  The data has
 * period 5 and the scale period 8 in units of 16 inputs, so two blocks
 * with the same data and scale are at least 40 blocks apart, which is
 * more than K holds.  For K <= 64 this is the plain pattern
 * k / 16 + r % 2 with scale 2^s.
 *
 * An F16 accumulator has too little precision for that: there, inputs
 * from k = 64 on are 0 and their blocks get scale 1, so C stays exact.
 * (A large scale would also overflow F16, and 0 × inf is NaN.)
 * ==================================================================== */

#define E8M0_ONE       0x7F  /* 2^0 */

enum in_fmt { IN_INT8, IN_INT4, IN_E4M3, IN_E2M1 };

/* Whether data fills all of K; with an F16 accumulator, only k < 64. */
static int layout_dense(int accum_sew)
{
    return accum_sew >= 4;
}

static int layout_val(int r, int k, int dense)
{
    if (!dense && k >= 64) {
        return 0;
    }
    return (k / 16 + r % 2) % 5;
}

/* Scale exponent of block s. */
static int layout_exp(int s, int block_size, int dense)
{
    if (!dense) {
        return s * block_size < 64 ? s : 0;
    }
    return s % 8;
}

/* E2M1 codes of the integers 0..4 (0, 1.0, 2.0, 3.0, 4.0) */
static const uint8_t e2m1_int[] = { 0x0, 0x2, 0x4, 0x5, 0x6 };

/* Store input k of a row-major buffer; 4-bit inputs: even k in low nibble. */
static void put_input(uint8_t *buf, int idx, enum in_fmt fmt, int v)
{
    if (fmt == IN_E2M1 || fmt == IN_INT4) {
        uint8_t nib = fmt == IN_E2M1 ? e2m1_int[v] : v & 0xF;
        buf[idx / 2] |= nib << (4 * (idx % 2));
        return;
    }
    buf[idx] = fmt == IN_E4M3 ? float_to_e4m3((float)v) : (uint8_t)v;
}

/* vsetvl with the vtype.bs bit chosen by block_size (32: bs=0, 16: bs=1) */
static uint64_t set_macc_vtype_blk(int block_size, int sew_bytes, int lmul,
                                   int lambda, uint64_t avl)
{
    if (block_size == 16) {
        return set_macc_vtype_bs16(sew_bytes, lmul, lambda, 0, 0, 0, avl);
    }
    return set_macc_vtype(sew_bytes, lmul, lambda, 0, 0, 0, avl);
}

/*
 * Whether run_ab_layout() can run a case.  It needs a legal C group and
 * more than one scale block.  A legal configuration has S <= R; the trap
 * cases exceed it on purpose.
 */
static int ab_layout_runs(int accum_sew, int widening, int lmul, int lambda,
                          int block_size, int expect_trap, uint64_t vlenb)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);
    int S = lambda * widening * lmul / block_size;
    int R = lambda * accum_sew / 2;     /* scale pairs per row */

    return mul_c >= 1 && mul_c <= 8 && M >= 1 && S >= 2 &&
           (expect_trap || S <= R);
}

/*
 * Core of the A/B layout and block-size tests.  With expect_trap set, the
 * MACC must raise an illegal-instruction exception and C is not checked;
 * otherwise it must not trap and C must match the reference.  A case that
 * ab_layout_runs() rejects is skipped and counts as a pass.
 */
static int run_ab_layout(int accum_sew, int widening, int lmul, int lambda,
                         int block_size, int expect_trap, uint64_t vlenb,
                         enum in_fmt fmt, emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);
    int K = lambda * widening * lmul;
    int S = K / block_size;
    int R = lambda * accum_sew / 2;     /* scale pairs per row */
    int dense = layout_dense(accum_sew);

    if (!ab_layout_runs(accum_sew, widening, lmul, lambda, block_size,
                        expect_trap, vlenb)) {
        return 0;
    }

    /* Row-major X[M][K]: one row per tile row. */
    uint8_t  *X = calloc(M * K, 1);
    uint8_t  *C = calloc(M * M, accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    for (int r = 0; r < M; r++) {
        for (int k = 0; k < K; k++) {
            put_input(X, r * K + k, fmt, layout_val(r, k, dense));
        }
    }

    /* pair at v0[r*R + s]: scale_A (low) = 2^layout_exp(s), scale_B = 1. */
    for (int r = 0; r < M; r++) {
        for (int s = 0; s < S && s < R; s++) {
            int e = layout_exp(s, block_size, dense);

            scale_buf[r * R + s] = (uint16_t)E8M0_ONE << 8 | (E8M0_ONE + e);
        }
    }
    load_scale_v0(scale_buf, vlenb);

    /* Zero all mul_c registers of C; LMUL may be smaller than mul_c. */
    set_macc_vtype_blk(block_size, accum_sew, mul_c, lambda, (uint64_t)M * M);
    DO_VXOR_V24();

    /* Load A and B: M rows of lambda*lmul SEW slots = K inputs each. */
    uint64_t vl = (uint64_t)M * lambda * lmul;
    set_macc_vtype_blk(block_size, accum_sew, lmul, lambda, vl);
    DO_TILE(INSN_VMTL_V8,  X, (uint64_t)lambda * lmul);
    DO_TILE(INSN_VMTL_V16, X, (uint64_t)lambda * lmul);

    /* N = vl / (lambda*lmul) = M output columns. */
    int trapped = emit_traps(emit);

    int fail = 0;
    if (trapped != expect_trap) {
        printf("FAIL %s m%d l%d bs%d: %s\n", label, lmul, lambda, block_size,
               trapped ? "raised illegal instruction"
                       : "did not raise illegal instruction");
        fail = 1;
    }
    if (trapped || expect_trap) {
        free(X); free(C); free(scale_buf);
        return fail;
    }

    /* Store C with the C group geometry: LMUL = mul_c, LD = M. */
    set_macc_vtype_blk(block_size, accum_sew, mul_c, lambda, (uint64_t)M * M);
    DO_TILE(INSN_VMTS_V24, C, (uint64_t)M);

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            double ref = 0;
            for (int k = 0; k < K; k++) {
                double scale = ldexp(1.0, layout_exp(k / block_size,
                                                      block_size, dense));
                ref += scale * layout_val(i, k, dense) *
                       layout_val(j, k, dense);
            }

            uint64_t exp = int_to_accum_raw(ref, accum_sew, 0);
            uint64_t got = read_elem(C, i * M + j, accum_sew);
            if (got == exp) {
                continue;
            }
            printf("FAIL %s m%d l%d bs%d K=%d: C[%d][%d] got %.6g exp %.6g\n",
                   label, lmul, lambda, block_size, K, i, j,
                   accum_raw_to_double(got, accum_sew, 0), ref);
            fail = 1;
        }
    }

    free(X); free(C); free(scale_buf);
    return fail;
}

static int test_ab_layout(int accum_sew, int widening, int lmul, int lambda,
                          uint64_t vlenb, enum in_fmt fmt,
                          emit_fn emit, const char *label)
{
    return run_ab_layout(accum_sew, widening, lmul, lambda, 32, 0, vlenb,
                         fmt, emit, label);
}

/*
 * ====================================================================
 * Block size 16 legality: W × LMUL ≤ SEW, with SEW in bits
 *
 * With bs = 1 and vm = 0 the instruction is illegal when W × LMUL > SEW.
 * The cases sit on both sides of the bound given in the spec table
 * "Maximum LMUL imposed by block size 16": the largest legal LMUL must
 * run and give the right result with 16-element blocks, and the next
 * LMUL must raise an illegal-instruction exception.  A bound computed
 * with SEW in bytes, or with the vsew encoding, rejects every legal case
 * below.
 *
 * Lambda is not fixed: each case takes the smallest lambda for which
 * run_ab_layout() can run it at the current VLEN, so every case runs at
 * every VLEN.  A case for which no lambda fits is reported as a failure.
 * ====================================================================
 */

static int test_bs16_legality(int accum_sew, int widening, int lmul,
                              uint64_t vlenb, enum in_fmt fmt,
                              emit_fn emit, const char *label)
{
    int expect_trap = widening * lmul > accum_sew * 8;

    for (int lambda = 1; lambda <= 64; lambda *= 2) {
        if (ab_layout_runs(accum_sew, widening, lmul, lambda, 16,
                           expect_trap, vlenb)) {
            return run_ab_layout(accum_sew, widening, lmul, lambda, 16,
                                 expect_trap, vlenb, fmt, emit, label);
        }
    }
    printf("FAIL %s m%d bs16: no lambda gives a legal C group at VLEN %d\n",
           label, lmul, (int)vlenb * 8);
    return 1;
}

/* ====================================================================
 * MXINT operand order: A is read from vs1 (v16), B from vs2 (v8).
 *
 * The uniform fills used above give the same result with the operands
 * swapped.  Here only A[0][0] and B[0][1] are 1, so C[0][1] must be 1.0
 * and every other element 0; with A and B swapped, the 1.0 lands in
 * C[1][0] instead.
 *
 * Every block scale is 2^(2 * (scale_e8m0 - 127)), applied exactly to the
 * block sum before it is rounded to the C format.  With 0xFE (2^254) the
 * zero blocks stay +0 and C[0][1] overflows to +inf below F64; with 0x01
 * (2^-252) C[0][1] underflows to +0 below F64.
 *
 * LMUL is 1, so row i of A and column j of B each take lambda SEW-wide
 * slots of their register, in order.  The first input element of a slot
 * is its low byte (or low nibble), whatever the input width.
 * ==================================================================== */

static int test_mxint_operands(int accum_sew,  /* 2=f16/bf16, 4=f32, 8=f64 */
                               int lambda, uint64_t vlenb,
                               int altfmt,     /* 0=f16/f32/f64, 1=bf16 */
                               uint8_t scale_e8m0,
                               emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);

    /* C needs a register group of 1..8 and at least two rows and columns. */
    if (mul_c < 1 || mul_c > 8 || M < 2) {
        return 0;
    }

    uint64_t vl_ab = vlenb / accum_sew;         /* M rows/columns at LMUL=1 */
    uint64_t vl_c  = (uint64_t)M * M;           /* full row-major C tile */

    uint8_t *A_buf  = calloc(vlenb, 1);
    uint8_t *B_buf  = calloc(vlenb, 1);
    uint8_t *C_dst  = calloc(vl_c, accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    A_buf[0] = 1;                               /* A[0][0] */
    B_buf[lambda * accum_sew] = 1;              /* B[0][1] */

    /* Every scale pair: scale_A = scale_B = scale_e8m0 */
    for (int i = 0; i < (int)(vlenb / 2); i++) {
        scale_buf[i] = (uint16_t)scale_e8m0 << 8 | scale_e8m0;
    }
    double sc = ldexp(1.0, 2 * (scale_e8m0 - 127));

    load_scale_v0(scale_buf, vlenb);

    /* Zero all mul_c registers of C. */
    set_macc_vtype(accum_sew, mul_c, lambda, altfmt, 0, 0, vl_c);
    DO_VXOR_V24();

    set_macc_vtype(accum_sew, 1, lambda, altfmt, 0, 0, vl_ab);
    DO_TILE(INSN_VMTL_V16, A_buf, (uint64_t)lambda);
    DO_TILE(INSN_VMTL_V8,  B_buf, (uint64_t)lambda);
    emit();

    set_macc_vtype(accum_sew, mul_c, lambda, altfmt, 0, 0, vl_c);
    DO_TILE(INSN_VMTS_V24, C_dst, (uint64_t)M);

    int fail = 0;
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < M; col++) {
            double expected_d = (row == 0 && col == 1) ? sc : 0.0;
            uint64_t expected = int_to_accum_raw(expected_d, accum_sew, altfmt);
            uint64_t got = read_elem(C_dst, row * M + col, accum_sew);
            if (got != expected) {
                printf("FAIL %s sc=0x%02x lam=%d: C[%d][%d] got 0x%lx (%g) "
                       "exp %g\n",
                       label, scale_e8m0, lambda, row, col, (unsigned long)got,
                       accum_raw_to_double(got, accum_sew, altfmt),
                       expected_d);
                fail = 1;
            }
        }
    }

    free(A_buf); free(B_buf); free(C_dst); free(scale_buf);
    return fail;
}

/*
 * ====================================================================
 * NaN E8M0 scale
 *
 * The E8M0 encoding 0xFF is NaN.  If scale_A or scale_B of a block is NaN,
 * the output element is the default NaN of the accumulator format and its
 * evaluation stops at that block.  Reading and combining the scales raise
 * no exception flags.
 *
 * A and B are all ones.  The scale of block nan_blk is NaN for scale_A of
 * row 1 and for scale_B of column 2; every other scale is 1.0.  Row 1 and
 * column 2 of C must be the default NaN, every other element K_eff, and
 * fflags must stay clear: all other arithmetic is exact.
 * ====================================================================
 */

static uint64_t default_nan(int accum_sew, int altfmt)
{
    switch (accum_sew) {
    case 1:
        return altfmt ? 0x7E : 0x7F;    /* E5M2 or E4M3 */
    case 2:
        return altfmt ? 0x7FC0 : 0x7E00;
    case 4:
        return 0x7FC00000u;
    default:
        return 0x7FF8000000000000ull;
    }
}

static int test_nan_scale(int accum_sew, int widening, int lmul, int lambda,
                          int altfmt, int in_bytes, uint16_t one,
                          int nan_blk, uint64_t vlenb,
                          emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);
    int K = lambda * widening * lmul;
    int S = (K + 31) / 32;              /* bs = 0: 32-element blocks */
    int R = lambda * accum_sew / 2;     /* scale pairs per row */

    /* Need a legal C group, rows 1 and 2, and block nan_blk. */
    if (mul_c < 1 || mul_c > 8 || M < 3 || nan_blk >= S || S > R) {
        return 0;
    }

    size_t ab_bytes = (size_t)vlenb * lmul;     /* one A or B group */
    uint8_t  *X = malloc(ab_bytes);
    uint8_t  *C = calloc((size_t)M * (size_t)M, (size_t)accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    /* All inputs one; for 4-bit inputs one holds two packed nibbles. */
    for (size_t b = 0; b < ab_bytes; b += in_bytes) {
        write_elem(X, b / in_bytes, in_bytes, one);
    }

    for (int r = 0; r < M; r++) {
        for (int s = 0; s < S; s++) {
            scale_buf[r * R + s] = (uint16_t)E8M0_ONE << 8 | E8M0_ONE;
        }
    }
    scale_buf[1 * R + nan_blk] = (uint16_t)E8M0_ONE << 8 | 0xFF;  /* A, row 1 */
    scale_buf[2 * R + nan_blk] = (uint16_t)0xFF << 8 | E8M0_ONE;  /* B, col 2 */
    load_scale_v0(scale_buf, vlenb);

    /* Zero all mul_c registers of C. */
    set_macc_vtype(accum_sew, mul_c, lambda, altfmt, 0, 0, (uint64_t)M * M);
    DO_VXOR_V24();

    /* M rows of lambda*lmul SEW slots; N = M output columns. */
    set_macc_vtype(accum_sew, lmul, lambda, altfmt, 0, 0,
                   (uint64_t)M * lambda * lmul);
    DO_TILE(INSN_VMTL_V8,  X, (uint64_t)lambda * lmul);
    DO_TILE(INSN_VMTL_V16, X, (uint64_t)lambda * lmul);

    uint64_t fflags;
    asm volatile("csrw fflags, zero" : : : "memory");
    emit();
    asm volatile("csrr %0, fflags" : "=r"(fflags) : : "memory");

    set_macc_vtype(accum_sew, mul_c, lambda, altfmt, 0, 0, (uint64_t)M * M);
    DO_TILE(INSN_VMTS_V24, C, (uint64_t)M);

    int fail = 0;
    if (fflags) {
        printf("FAIL %s m%d l%d blk%d: fflags 0x%lx, expected 0\n",
               label, lmul, lambda, nan_blk, (unsigned long)fflags);
        fail = 1;
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            uint64_t exp = (i == 1 || j == 2)
                         ? default_nan(accum_sew, altfmt)
                         : int_to_accum_raw(K, accum_sew, altfmt);
            uint64_t got = read_elem(C, i * M + j, accum_sew);
            if (got != exp) {
                printf("FAIL %s m%d l%d blk%d: C[%d][%d] got 0x%lx "
                       "exp 0x%lx\n", label, lmul, lambda, nan_blk, i, j,
                       (unsigned long)got, (unsigned long)exp);
                fail = 1;
            }
        }
    }

    free(X); free(C); free(scale_buf);
    return fail;
}

/*
 * ====================================================================
 * Exact E8M0 scaling
 *
 * The exponents of the two scales are added as integers and applied
 * exactly to the block sum; neither scale nor their product is rounded,
 * and combining them raises no flags.  Every A and B input is `in` and
 * every scale pair is (scale_a, scale_b), so each element of C, c_init
 * before the instruction, must become `expect`.  The scale products used
 * here cannot be represented in float32 or in the C format, although all
 * but the overflowing result can.
 * ====================================================================
 */

/* As test_exact_scale(), with altfmt_a and altfmt_b for the A and B types. */
/* 1 if lambda gives a legal C group and a scale pair for every block */
static int exact_scale_legal(int accum_sew, int widening, int lmul,
                             int lambda, uint64_t vlenb)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);
    int K = lambda * widening * lmul;
    int S = (K + 31) / 32;              /* bs = 0: 32-element blocks */
    int R = lambda * accum_sew / 2;     /* scale pairs per row */

    return mul_c >= 1 && mul_c <= 8 && M >= 1 && S <= R;
}

/*
 * Load X as both A and B, every scale as scale_a and scale_b, and every
 * element of C as c_init; run emit and check each element of C and the
 * flags.  X holds one A or B group: M rows of lambda * lmul SEW slots.
 */
static int run_exact_scale(int accum_sew, int widening, int lmul,
                           int lambda, int altfmt, int altfmt_a,
                           int altfmt_b, const uint8_t *X,
                           uint8_t scale_a, uint8_t scale_b,
                           uint64_t c_init,
                           uint64_t expect, uint64_t expect_fflags,
                           uint64_t vlenb, emit_fn emit, const char *label)
{
    int M = vlenb / (accum_sew * lambda);
    int mul_c = vlenb / (accum_sew * lambda * lambda);
    int K = lambda * widening * lmul;
    int S = (K + 31) / 32;              /* bs = 0: 32-element blocks */
    int R = lambda * accum_sew / 2;     /* scale pairs per row */

    uint8_t  *C = calloc((size_t)M * (size_t)M, (size_t)accum_sew);
    uint16_t *scale_buf = calloc(vlenb / 2, sizeof(uint16_t));

    for (int r = 0; r < M; r++) {
        for (int s = 0; s < S; s++) {
            scale_buf[r * R + s] = (uint16_t)scale_b << 8 | scale_a;
        }
    }
    load_scale_v0(scale_buf, vlenb);

    /* Set every element of C to c_init. */
    for (int e = 0; e < M * M; e++) {
        write_elem(C, e, accum_sew, c_init);
    }
    set_macc_vtype(accum_sew, mul_c, lambda, altfmt, 0, 0, (uint64_t)M * M);
    DO_TILE(INSN_VMTL_V24, C, (uint64_t)M);

    /* M rows of lambda*lmul SEW slots; N = M output columns. */
    set_macc_vtype(accum_sew, lmul, lambda, altfmt, altfmt_a, altfmt_b,
                   (uint64_t)M * lambda * lmul);
    DO_TILE(INSN_VMTL_V8,  X, (uint64_t)lambda * lmul);
    DO_TILE(INSN_VMTL_V16, X, (uint64_t)lambda * lmul);

    uint64_t fflags;
    asm volatile("csrw fflags, zero" : : : "memory");
    emit();
    asm volatile("csrr %0, fflags" : "=r"(fflags) : : "memory");

    set_macc_vtype(accum_sew, mul_c, lambda, altfmt, 0, 0, (uint64_t)M * M);
    DO_TILE(INSN_VMTS_V24, C, (uint64_t)M);

    int fail = 0;
    if (fflags != expect_fflags) {
        printf("FAIL %s m%d l%d: fflags 0x%lx, expected 0x%lx\n",
               label, lmul, lambda, (unsigned long)fflags,
               (unsigned long)expect_fflags);
        fail = 1;
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            uint64_t got = read_elem(C, i * M + j, accum_sew);
            if (got != expect) {
                printf("FAIL %s m%d l%d: C[%d][%d] got 0x%lx exp 0x%lx\n",
                       label, lmul, lambda, i, j,
                       (unsigned long)got, (unsigned long)expect);
                fail = 1;
            }
        }
    }

    free(C); free(scale_buf);
    return fail;
}

static int test_exact_scale_ab(int accum_sew, int widening, int lmul,
                               int lambda, int altfmt, int altfmt_a,
                               int altfmt_b, int in_bytes, uint16_t in,
                               uint8_t scale_a, uint8_t scale_b,
                               uint64_t c_init,
                               uint64_t expect, uint64_t expect_fflags,
                               uint64_t vlenb, emit_fn emit,
                               const char *label)
{
    if (!exact_scale_legal(accum_sew, widening, lmul, lambda, vlenb)) {
        return 0;
    }

    size_t ab_bytes = (size_t)vlenb * lmul;     /* one A or B group */
    uint8_t *X = malloc(ab_bytes);

    for (size_t b = 0; b < ab_bytes; b += in_bytes) {
        write_elem(X, b / in_bytes, in_bytes, in);
    }

    int fail = run_exact_scale(accum_sew, widening, lmul, lambda, altfmt,
                               altfmt_a, altfmt_b, X, scale_a, scale_b,
                               c_init, expect, expect_fflags, vlenb, emit,
                               label);
    free(X);
    return fail;
}

/*
 * vfwmmacc F32 -> F64 with scale 2^0.  The first group of each row has
 * the products big * big and 2^-149 * 2^-149, so its exact sum S spans
 * about 500 bits; every other input is zero.  lambda is the least one
 * with a legal C group.
 */
static int test_wide_sum(uint32_t big, uint64_t c_init, uint64_t expect,
                         uint64_t expect_fflags, uint64_t vlenb,
                         const char *label)
{
    int lambda = 1;

    while (!exact_scale_legal(8, 2, 1, lambda, vlenb)) {
        lambda *= 2;
    }

    int M = vlenb / (8 * lambda);
    uint8_t *X = calloc(vlenb, 1);

    for (int r = 0; r < M; r++) {
        write_elem(X, r * lambda * 2, 4, big);
        write_elem(X, r * lambda * 2 + 1, 4, 1);
    }

    int fail = run_exact_scale(8, 2, 1, lambda, 0, 0, 0, X, 0x7F, 0x7F,
                               c_init, expect, expect_fflags, vlenb,
                               emit_vfwmmacc_mx, label);
    free(X);
    return fail;
}

static int test_exact_scale(int accum_sew, int widening, int lmul, int lambda,
                            int altfmt, int in_bytes, uint16_t in,
                            uint8_t scale_a, uint8_t scale_b,
                            uint64_t c_init,
                            uint64_t expect, uint64_t expect_fflags,
                            uint64_t vlenb, emit_fn emit, const char *label)
{
    return test_exact_scale_ab(accum_sew, widening, lmul, lambda, altfmt,
                               0, 0, in_bytes, in, scale_a, scale_b, c_init,
                               expect, expect_fflags, vlenb, emit, label);
}

int main(int argc, char **argv)
{
    /*
     * With "mxint" as an argument, run only the MXINT tests. They need
     * Zvvfmmmx and the integer types, but no Zvvfmm FP type.
     * "rnd=xct", "rnd=rto" or "rnd=frm" gives the zvvm-rnd value of the
     * CPU, to select the expected values; the default is xct.
     */
    enum { RND_XCT, RND_RTO, RND_FRM } rnd = RND_XCT;
    int mxint_only = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "mxint") == 0) {
            mxint_only = 1;
        } else if (strcmp(argv[i], "rnd=xct") == 0) {
            rnd = RND_XCT;
        } else if (strcmp(argv[i], "rnd=rto") == 0) {
            rnd = RND_RTO;
        } else if (strcmp(argv[i], "rnd=frm") == 0) {
            rnd = RND_FRM;
        } else {
            printf("unknown argument %s\n", argv[i]);
            return 1;
        }
    }

    struct sigaction sa = { .sa_handler = sigill_handler };
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, NULL);

    /* Detect VLENB via the vlenb CSR (VLEN/8 in bytes). */
    uint64_t vlenb;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));

    /* Supported lambda values (1..64) */
    static const int lambdas[] = { 1, 2, 4, 8, 16, 32, 64 };
    int nl = sizeof(lambdas) / sizeof(lambdas[0]);

    int fail = 0;
    int tests = 0;

    for (int li = 0; li < nl; li++) {
        int lambda = lambdas[li];
        for (int lmul = 1; lmul <= 8; lmul *= 2) {

            if (!mxint_only) {
                /* ---- MX FP MACC: vfmmacc (same-width, widening=1) ---- */

                /* f32 × f32 → f32, scale = 1.0×1.0 = 1.0 */
                fail |= test_mx_fmmacc(4, 4, 1, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x7F,
                                       emit_vfmmacc_mx,
                                       "mx vfmmacc f32, sc=1.0");
                tests++;

                /* f32 × f32 → f32, scale = 2.0×1.0 = 2.0 */
                fail |= test_mx_fmmacc(4, 4, 1, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x80,
                                       emit_vfmmacc_mx,
                                       "mx vfmmacc f32, sc=2.0");
                tests++;

                /* f16 × f16 → f16, scale = 1.0 */
                fail |= test_mx_fmmacc(2, 2, 1, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x7F,
                                       emit_vfmmacc_mx,
                                       "mx vfmmacc f16, sc=1.0");
                tests++;

                /* bf16 × bf16 → bf16, scale = 1.0 */
                fail |= test_mx_fmmacc(2, 2, 1, lmul, lambda, vlenb,
                                       1, 1, 1, 0x7F, 0x7F,
                                       emit_vfmmacc_mx,
                                       "mx vfmmacc bf16, sc=1.0");
                tests++;

                /* ---- MX FP MACC: vfwmmacc (widening=2) ---- */

                /* e4m3 → f16, scale = 1.0 */
                fail |= test_mx_fmmacc(2, 1, 2, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x7F,
                                       emit_vfwmmacc_mx,
                                       "mx vfwmmacc e4m3->f16, sc=1.0");
                tests++;

                /* f16 → f32, scale = 1.0 */
                fail |= test_mx_fmmacc(4, 2, 2, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x7F,
                                       emit_vfwmmacc_mx,
                                       "mx vfwmmacc f16->f32, sc=1.0");
                tests++;

                /* f32 → f64, scale = 2.0 */
                fail |= test_mx_fmmacc(8, 4, 2, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x80,
                                       emit_vfwmmacc_mx,
                                       "mx vfwmmacc f32->f64, sc=2.0");
                tests++;

                /* ---- MX FP MACC: vfqwmmacc (widening=4) ---- */

                /* e4m3 → f32, scale = 1.0 */
                fail |= test_mx_fmmacc(4, 1, 4, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x7F,
                                       emit_vfqwmmacc_mx,
                                       "mx vfqwmmacc e4m3->f32, sc=1.0");
                tests++;

                /* f16 → f64, scale = 1.0 */
                fail |= test_mx_fmmacc(8, 2, 4, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x7F,
                                       emit_vfqwmmacc_mx,
                                       "mx vfqwmmacc f16->f64, sc=1.0");
                tests++;
            }

            /* ---- MXINT: vfwimmacc (vm=0 of vwmmacc, widening=2) ---- */

            /* I8×I8 → F16, a=2, b=3 */
            fail |= test_mxint(2, 1, 2, lmul, lambda, vlenb,
                               0, 2, 3, 0x7F, 0x7F,
                               emit_vwmmacc_mx,
                               "mxint vfwimmacc I8->F16");
            tests++;

            /* I8×I8 → BF16, scale=2.0, a=-1, b=1 */
            fail |= test_mxint(2, 1, 2, lmul, lambda, vlenb,
                               1, -1, 1, 0x7F, 0x80,
                               emit_vwmmacc_mx,
                               "mxint vfwimmacc I8->BF16 sc=2.0");
            tests++;

            /* I16×I16 → F32, a=1, b=2 */
            fail |= test_mxint(4, 2, 2, lmul, lambda, vlenb,
                               0, 1, 2, 0x7F, 0x7F,
                               emit_vwmmacc_mx,
                               "mxint vfwimmacc I16->F32");
            tests++;

            /* ---- MXINT: vfqwimmacc (vm=0 of vqwmmacc, widening=4) ---- */

            /* I8×I8 → F32, a=3, b=4 */
            fail |= test_mxint(4, 1, 4, lmul, lambda, vlenb,
                               0, 3, 4, 0x7F, 0x7F,
                               emit_vqwmmacc_mx,
                               "mxint vfqwimmacc I8->F32");
            tests++;

            /* I8×I8 → F32, scale=2.0, a=1, b=-1 */
            fail |= test_mxint(4, 1, 4, lmul, lambda, vlenb,
                               0, 1, -1, 0x7F, 0x80,
                               emit_vqwmmacc_mx,
                               "mxint vfqwimmacc I8->F32 sc=2.0");
            tests++;

            /* I16×I16 → F64, a=5, b=6 */
            fail |= test_mxint(8, 2, 4, lmul, lambda, vlenb,
                               0, 5, 6, 0x7F, 0x7F,
                               emit_vqwmmacc_mx,
                               "mxint vfqwimmacc I16->F64");
            tests++;

            if (!mxint_only) {
                /* ---- MX FP MACC: vf8wmmacc (widening=8) ---- */

                /* e4m3 → f64, scale = 1.0 */
                fail |= test_mx_fmmacc(8, 1, 8, lmul, lambda, vlenb,
                                       0, 0, 0, 0x7F, 0x7F,
                                       emit_vf8wmmacc_mx,
                                       "mx vf8wmmacc e4m3->f64, sc=1.0");
                tests++;

                /* e5m2 → f64, scale = 2.0 */
                fail |= test_mx_fmmacc(8, 1, 8, lmul, lambda, vlenb,
                                       0, 1, 1, 0x7F, 0x80,
                                       emit_vf8wmmacc_mx,
                                       "mx vf8wmmacc e5m2->f64, sc=2.0");
                tests++;
            }

            /* ---- MXINT: vf8wimmacc (vm=0 of v8wmmacc, widening=8) ---- */

            /* I8×I8 → F64, a=2, b=3 */
            fail |= test_mxint(8, 1, 8, lmul, lambda, vlenb,
                               0, 2, 3, 0x7F, 0x7F,
                               emit_v8wmmacc_mx,
                               "mxint vf8wimmacc I8->F64");
            tests++;

            /* I8×I8 → F64, scale=2.0, a=1, b=-1 */
            fail |= test_mxint(8, 1, 8, lmul, lambda, vlenb,
                               0, 1, -1, 0x7F, 0x80,
                               emit_v8wmmacc_mx,
                               "mxint vf8wimmacc I8->F64 sc=2.0");
            tests++;

            /*
             * ---- Combined scale outside the C format's range ----
             * The combined E8M0 exponent is applied exactly to the block
             * sum, which is then rounded to the C format: neither scale
             * nor their product is converted to it.  A zero block adds
             * +0 whatever the scale (no inf * 0), and a scale product
             * outside float32 still gives a normal f64 result.
             */
            if (!mxint_only) {
                fail |= test_mx_fmmacc_in(2, 2, 1, lmul, lambda, vlenb,
                                          0, 0, 0, 0xFE, 0xFE, 1,
                                          emit_vfmmacc_mx,
                                          "mx vfmmacc f16 zero, sc=2^254");
                fail |= test_mx_fmmacc_in(2, 2, 1, lmul, lambda, vlenb,
                                          1, 1, 1, 0xFE, 0xFE, 1,
                                          emit_vfmmacc_mx,
                                          "mx vfmmacc bf16 zero, sc=2^254");
                fail |= test_mx_fmmacc_in(4, 4, 1, lmul, lambda, vlenb,
                                          0, 0, 0, 0xFE, 0xFE, 1,
                                          emit_vfmmacc_mx,
                                          "mx vfmmacc f32 zero, sc=2^254");
                fail |= test_mx_fmmacc_in(2, 1, 2, lmul, lambda, vlenb,
                                          0, 0, 0, 0x9E, 0x7F, 1,
                                          emit_vfwmmacc_mx,
                                          "mx vfwmmacc e4m3->f16 zero, "
                                          "sc=2^31");
                fail |= test_mx_fmmacc(8, 4, 2, lmul, lambda, vlenb,
                                       0, 0, 0, 0xFE, 0xFE,
                                       emit_vfwmmacc_mx,
                                       "mx vfwmmacc f32->f64, sc=2^254");
                fail |= test_mx_fmmacc(8, 4, 2, lmul, lambda, vlenb,
                                       0, 0, 0, 0x01, 0x01,
                                       emit_vfwmmacc_mx,
                                       "mx vfwmmacc f32->f64, sc=2^-252");
                tests += 6;
            }

            fail |= test_mxint(2, 1, 2, lmul, lambda, vlenb,
                               0, 0, 3, 0xFE, 0xFE,
                               emit_vwmmacc_mx,
                               "mxint vfwimmacc I8->F16 zero, sc=2^254");
            fail |= test_mxint(2, 1, 2, lmul, lambda, vlenb,
                               1, 0, 3, 0xFE, 0xFE,
                               emit_vwmmacc_mx,
                               "mxint vfwimmacc I8->BF16 zero, sc=2^254");
            fail |= test_mxint(4, 1, 4, lmul, lambda, vlenb,
                               0, 0, 3, 0xFE, 0xFE,
                               emit_vqwmmacc_mx,
                               "mxint vfqwimmacc I8->F32 zero, sc=2^254");
            tests += 3;

            /* ---- BS=16 tests ---- */
            /* BS=16 legality: W × LMUL ≤ SEW.
             * For vfqwmmacc (W=4): need 4*LMUL ≤ SEW_val.
             * With SEW=16 (sewval=16): LMUL ≤ 4.
             * k_eff = lambda*4*LMUL; for S>1 with BS=16: k_eff > 16.
             * Example: lambda=2, W=4, LMUL=4 → k_eff=32, S=2. */

            if (!mxint_only) {
                /* MX FP BS=16: e4m3→f32, sc=1.0 (2 scale blocks) */
                fail |= test_mx_fmmacc_bs16(4, 1, 4, lmul, lambda, vlenb,
                                            0, 0, 0, 0x7F, 0x7F,
                                            emit_vfqwmmacc_mx,
                                            "mx-bs16 vfqwmmacc e4m3->f32");
                tests++;
            }

            /* MXINT BS=16: I8→F32, a=2, b=3, sc=1.0 */
            fail |= test_mxint_bs16(4, 1, 4, lmul, lambda, vlenb,
                                    0, 2, 3, 0x7F, 0x7F,
                                    emit_vqwmmacc_mx,
                                    "mxint-bs16 vfqwimmacc I8->F32");
            tests++;
        }

        /* ---- MXINT operand order, one call per helper ---- */
        static const struct {
            int accum_sew, altfmt;
            emit_fn emit;
            const char *label;
        } operand_tests[] = {
            { 2, 0, emit_vwmmacc_mx,  "mxint operands vfwimmacc I8->F16" },
            { 2, 1, emit_vwmmacc_mx,  "mxint operands vfwimmacc I8->BF16" },
            { 4, 0, emit_vwmmacc_mx,  "mxint operands vfwimmacc I16->F32" },
            { 2, 0, emit_vqwmmacc_mx, "mxint operands vfqimmacc I4->F16" },
            { 2, 1, emit_vqwmmacc_mx, "mxint operands vfqimmacc I4->BF16" },
            { 4, 0, emit_vqwmmacc_mx, "mxint operands vfqimmacc I8->F32" },
            { 8, 0, emit_vqwmmacc_mx, "mxint operands vfqimmacc I16->F64" },
            { 4, 0, emit_v8wmmacc_mx, "mxint operands vf8wimmacc I4->F32" },
            { 8, 0, emit_v8wmmacc_mx, "mxint operands vf8wimmacc I8->F64" },
        };
        static const uint8_t operand_scales[] = { 0x7F, 0xFE, 0x01 };
        for (int t = 0; t < sizeof(operand_tests) / sizeof(operand_tests[0]);
             t++) {
            for (int sc = 0; sc < sizeof(operand_scales); sc++) {
                fail |= test_mxint_operands(operand_tests[t].accum_sew,
                                            lambda, vlenb,
                                            operand_tests[t].altfmt,
                                            operand_scales[sc],
                                            operand_tests[t].emit,
                                            operand_tests[t].label);
                tests++;
            }
        }
    }

    /*
     * NaN E8M0 scale, for each MX helper: byte and 4-bit FP inputs, byte
     * and 4-bit integer inputs.  The LMUL = 8 cases have K_eff = 64, so
     * the NaN sits in the second block.
     */
    static const struct {
        int accum_sew, widening, lmul, lambda, altfmt, in_bytes;
        uint16_t one;           /* encoding of 1 (two nibbles if 4-bit) */
        int nan_blk;
        int mxint;              /* also runs in "mxint" mode */
        emit_fn emit;
        const char *label;
    } nan_tests[] = {
        { 2, 2, 1, 2, 0, 1, 0x38,   0, 0, emit_vfwmmacc_mx,
          "nan-scale vfwmmacc e4m3->f16" },
        { 4, 4, 1, 1, 0, 1, 0x38,   0, 0, emit_vfqwmmacc_mx,
          "nan-scale vfqwmmacc e4m3->f32" },
        { 8, 8, 1, 1, 0, 1, 0x38,   0, 0, emit_vf8wmmacc_mx,
          "nan-scale vf8wmmacc e4m3->f64" },
        { 4, 8, 1, 1, 0, 1, 0x22,   0, 0, emit_vf8wmmacc_mx,
          "nan-scale vf8wmmacc e2m1->f32" },
        { 1, 2, 1, 2, 0, 1, 0x22,   0, 0, emit_vfwmmacc_mx,
          "nan-scale vfwmmacc e2m1->e4m3" },
        { 1, 2, 1, 2, 1, 1, 0x22,   0, 0, emit_vfwmmacc_mx,
          "nan-scale vfwmmacc e2m1->e5m2" },
        { 4, 8, 8, 1, 0, 1, 0x22,   1, 0, emit_vf8wmmacc_mx,
          "nan-scale vf8wmmacc e2m1->f32" },
        { 2, 2, 1, 2, 0, 1, 0x01,   0, 1, emit_vwmmacc_mx,
          "nan-scale vfwimmacc I8->F16" },
        { 2, 2, 1, 2, 1, 1, 0x01,   0, 1, emit_vwmmacc_mx,
          "nan-scale vfwimmacc I8->BF16" },
        { 4, 4, 1, 1, 0, 1, 0x01,   0, 1, emit_vqwmmacc_mx,
          "nan-scale vfqwimmacc I8->F32" },
        { 8, 4, 1, 1, 0, 2, 0x0001, 0, 1, emit_vqwmmacc_mx,
          "nan-scale vfqwimmacc I16->F64" },
        { 4, 4, 8, 1, 0, 1, 0x01,   1, 1, emit_vqwmmacc_mx,
          "nan-scale vfqwimmacc I8->F32" },
        { 2, 4, 1, 2, 0, 1, 0x11,   0, 1, emit_vqwmmacc_mx,
          "nan-scale vfqimmacc I4->F16" },
        { 4, 8, 8, 1, 0, 1, 0x11,   1, 1, emit_v8wmmacc_mx,
          "nan-scale vf8wimmacc I4->F32" },
    };
    for (int t = 0; t < sizeof(nan_tests) / sizeof(nan_tests[0]); t++) {
        if (mxint_only && !nan_tests[t].mxint) {
            continue;
        }
        fail |= test_nan_scale(nan_tests[t].accum_sew, nan_tests[t].widening,
                               nan_tests[t].lmul, nan_tests[t].lambda,
                               nan_tests[t].altfmt, nan_tests[t].in_bytes,
                               nan_tests[t].one, nan_tests[t].nan_blk, vlenb,
                               nan_tests[t].emit, nan_tests[t].label);
        tests++;
    }

    /*
     * Exact E8M0 scaling, for each MX helper.  The comments give the block
     * sum and the combined exponent; fflags uses NX = 0x01 and OF = 0x04.
     */
    static const struct {
        int accum_sew, widening, lmul, lambda, altfmt, in_bytes;
        uint16_t in;            /* input encoding (two nibbles if 4-bit) */
        uint8_t scale_a, scale_b;
        uint64_t expect, expect_fflags;
        int mxint;              /* also runs in "mxint" mode */
        emit_fn emit;
        const char *label;
    } scale_tests[] = {
        /* 4 * 16 * 16 = 2^10, exponent -30: 2^-20, a subnormal of F16 */
        { 2, 2, 1, 2, 0, 1, 0x58,   0x70, 0x70, 0x0010, 0, 0,
          emit_vfwmmacc_mx, "exact-scale vfwmmacc e4m3->f16" },
        /* 2^10, exponent -150: 2^-140, a subnormal of F32 */
        { 4, 4, 1, 1, 0, 1, 0x58,   0x34, 0x34, 0x00000200, 0, 0,
          emit_vfqwmmacc_mx, "exact-scale vfqwmmacc e4m3->f32" },
        /* a zero block sum stays zero under the largest scales */
        { 4, 4, 1, 1, 0, 1, 0x00,   0xFE, 0xFE, 0, 0, 0,
          emit_vfqwmmacc_mx, "exact-scale vfqwmmacc e4m3->f32 zero" },
        /* 8 * 1 * 1 = 2^3, exponent 254: 2^257 */
        { 8, 8, 1, 1, 0, 1, 0x38,   0xFE, 0xFE, 0x5000000000000000ull, 0, 0,
          emit_vf8wmmacc_mx, "exact-scale vf8wmmacc e4m3->f64" },
        /* 2^3, exponent -150: 2^-147 */
        { 4, 8, 1, 1, 0, 1, 0x22,   0x34, 0x34, 0x00000004, 0, 0,
          emit_vf8wmmacc_mx, "exact-scale vf8wmmacc e2m1->f32" },
        /* two blocks of 2^5, exponent -150: 2^-145 + 2^-145 */
        { 4, 8, 8, 1, 0, 1, 0x22,   0x34, 0x34, 0x00000020, 0, 0,
          emit_vf8wmmacc_mx, "exact-scale vf8wmmacc e2m1->f32" },
        /*
         * Two groups of 2 * 1 * 1 = 2^1, exponent -10: each gives 2^-9,
         * the least value of E4M3, and C = 2 * 2^-9.
         */
        { 1, 2, 1, 2, 0, 1, 0x22,   0x79, 0x7B, 0x02, 0, 0,
          emit_vfwmmacc_mx, "exact-scale vfwmmacc e2m1->e4m3" },
        /* 2^1, exponent -17: 2^-16, the least value of E5M2, twice */
        { 1, 2, 1, 2, 1, 1, 0x22,   0x76, 0x77, 0x02, 0, 0,
          emit_vfwmmacc_mx, "exact-scale vfwmmacc e2m1->e5m2" },
        /* 4 * 16 * 16 = 2^10, exponent -30: 2^-20 */
        { 2, 2, 1, 2, 0, 1, 16,     0x70, 0x70, 0x0010, 0, 1,
          emit_vwmmacc_mx, "exact-scale vfwimmacc I8->F16" },
        /* 4 * 64 * 64 = 2^14, exponent -140: 2^-126 */
        { 2, 2, 1, 2, 1, 1, 64,     0x39, 0x39, 0x0080, 0, 1,
          emit_vwmmacc_mx, "exact-scale vfwimmacc I8->BF16" },
        /* 2^2, exponent 254: overflows F32 when rounded, without NV */
        { 4, 4, 1, 1, 0, 1, 1,      0xFE, 0xFE, 0x7F800000, 0x05, 1,
          emit_vqwmmacc_mx, "exact-scale vfqwimmacc I8->F32" },
        /* a zero block sum stays zero under the largest scales */
        { 4, 4, 1, 1, 0, 1, 0,      0xFE, 0xFE, 0, 0, 1,
          emit_vqwmmacc_mx, "exact-scale vfqwimmacc I8->F32 zero" },
        /* 2^2, exponent 254: 2^256 */
        { 8, 4, 1, 1, 0, 2, 1,      0xFE, 0xFE, 0x4FF0000000000000ull, 0, 1,
          emit_vqwmmacc_mx, "exact-scale vfqwimmacc I16->F64" },
        /* 8 * 1 * 1 = 2^3, exponent -254: 2^-251 */
        { 8, 8, 1, 1, 0, 1, 1,      0x00, 0x00, 0x3040000000000000ull, 0, 1,
          emit_v8wmmacc_mx, "exact-scale vf8wimmacc I8->F64" },
        /* 8 * 4 * 4 = 2^7, exponent -30: 2^-23 */
        { 2, 4, 1, 2, 0, 1, 0x44,   0x70, 0x70, 0x0002, 0, 1,
          emit_vqwmmacc_mx, "exact-scale vfqimmacc I4->F16" },
        /* 8 * 1 * 1 = 2^3, exponent -150: 2^-147 */
        { 4, 8, 1, 1, 0, 1, 0x11,   0x34, 0x34, 0x00000004, 0, 1,
          emit_v8wmmacc_mx, "exact-scale vf8wimmacc I4->F32" },
    };
    for (int t = 0; t < sizeof(scale_tests) / sizeof(scale_tests[0]); t++) {
        if (mxint_only && !scale_tests[t].mxint) {
            continue;
        }
        fail |= test_exact_scale(scale_tests[t].accum_sew,
                                 scale_tests[t].widening,
                                 scale_tests[t].lmul, scale_tests[t].lambda,
                                 scale_tests[t].altfmt,
                                 scale_tests[t].in_bytes, scale_tests[t].in,
                                 scale_tests[t].scale_a,
                                 scale_tests[t].scale_b, 0,
                                 scale_tests[t].expect,
                                 scale_tests[t].expect_fflags, vlenb,
                                 scale_tests[t].emit, scale_tests[t].label);
        tests++;
    }

    /*
     * Each group is one sub-dot-product of W = 2 products (G = 1), and
     * its scaled exact sum S updates C as zvvm-rnd selects:
     *
     *   xct: C = round(C + S)
     *   rto: C = round(C + round_to_odd(S))
     *   frm: C = round(C + round(S))
     *
     * Every input is 16, so each group sum is 2 * 16 * 16 = 2^9.  The
     * modes differ only when the rounding of S is inexact and C is not
     * zero.  expect[] and expect_fflags[] are indexed xct, rto, frm.
     */
    static const struct {
        int lambda;
        uint8_t scale_a, scale_b;
        uint16_t c_init, expect[3];
        uint64_t expect_fflags[3];
        const char *label;
    } round_add_tests[] = {
        /*
         * lambda 1, one group, exponent 7: S = 2^16, C = -65504.
         * xct: 32 exactly.  rto: S becomes 65504 (OF, NX), C + 65504 = +0.
         * frm: S becomes +inf (OF, NX), C + inf = +inf.
         * Only VLEN 128 has a legal C group for lambda 1.
         */
        { 1, 0x82, 0x83, 0xFBFF, { 0x5000, 0x0000, 0x7C00 },
          { 0x00, 0x05, 0x05 },
          "round-add vfwmmacc e4m3->f16 overflow" },
        /*
         * lambda 2, two groups in one block, exponent 6: each group adds
         * 2^15 exactly, -65504 + 32768 + 32768 = 32, in every mode.
         * Rounding the block sum 2^16 instead would give +inf (OF, NX).
         */
        { 2, 0x82, 0x82, 0xFBFF, { 0x5000, 0x5000, 0x5000 },
          { 0x00, 0x00, 0x00 },
          "round-add vfwmmacc e4m3->f16 per group" },
        /*
         * lambda 2, exponent -36: each group has S = 2^-27, below the
         * least F16 subnormal 2^-24, and C = 2^-14.
         * xct: 2^-14 + 2^-27 rounds to 2^-14 (NX), twice.
         * rto: S becomes 2^-24 (UF, NX), C = 2^-14 + 2 * 2^-24 (0x0402).
         * frm: S becomes +0 (UF, NX), C stays 2^-14.
         */
        { 2, 0x6D, 0x6D, 0x0400, { 0x0400, 0x0402, 0x0400 },
          { 0x01, 0x03, 0x03 },
          "round-add vfwmmacc e4m3->f16 underflow" },
    };
    for (int t = 0; !mxint_only &&
         t < sizeof(round_add_tests) / sizeof(round_add_tests[0]); t++) {
        fail |= test_exact_scale(2, 2, 1, round_add_tests[t].lambda, 0, 1,
                                 0x58,
                                 round_add_tests[t].scale_a,
                                 round_add_tests[t].scale_b,
                                 round_add_tests[t].c_init,
                                 round_add_tests[t].expect[rnd],
                                 round_add_tests[t].expect_fflags[rnd], vlenb,
                                 emit_vfwmmacc_mx, round_add_tests[t].label);
        tests++;
    }

    /*
     * C + S with C not zero, the same in every mode: C far above S, C far
     * below S (with rnd = xct, the smaller one stands for a sticky bit),
     * and C + S = 0.  The inputs are 1.0 (0x38) or 16 (0x58).
     */
    static const struct {
        int accum_sew, widening, lambda;
        uint16_t in;
        uint8_t scale_a, scale_b;
        uint64_t c_init, expect, expect_fflags;
        emit_fn emit;
        const char *label;
    } c_add_tests[] = {
        /* 1 + 8 * 2^-254 rounds to 1 (NX) */
        { 8, 8, 1, 0x38, 0x00, 0x00, 0x3FF0000000000000ull,
          0x3FF0000000000000ull, 0x01, emit_vf8wmmacc_mx,
          "c-add vf8wmmacc e4m3->f64 C far above S" },
        /* 2^-1074 + 8 * 2^254 rounds to 2^257 (NX) */
        { 8, 8, 1, 0x38, 0xFE, 0xFE, 0x0000000000000001ull,
          0x5000000000000000ull, 0x01, emit_vf8wmmacc_mx,
          "c-add vf8wmmacc e4m3->f64 C far below S" },
        /* -2^-20 + 2^-21 + 2^-21 = +0, exactly */
        { 2, 2, 2, 0x58, 0x70, 0x70, 0x8010, 0x0000, 0x00,
          emit_vfwmmacc_mx, "c-add vfwmmacc e4m3->f16 cancel" },
    };
    for (int t = 0; !mxint_only &&
         t < sizeof(c_add_tests) / sizeof(c_add_tests[0]); t++) {
        fail |= test_exact_scale(c_add_tests[t].accum_sew,
                                 c_add_tests[t].widening, 1,
                                 c_add_tests[t].lambda, 0, 1,
                                 c_add_tests[t].in,
                                 c_add_tests[t].scale_a,
                                 c_add_tests[t].scale_b,
                                 c_add_tests[t].c_init,
                                 c_add_tests[t].expect,
                                 c_add_tests[t].expect_fflags, vlenb,
                                 c_add_tests[t].emit, c_add_tests[t].label);
        tests++;
    }

    /*
     * The W products of a group are summed exactly, and C is updated once
     * per group, not once per block.  Rounding after each product in the
     * C format, with one update per block, gives the values in brackets.
     */
    static const struct {
        int lambda, lmul;
        uint16_t in;
        uint8_t scale_a, scale_b;
        uint16_t c_init, expect;
        uint64_t expect_fflags;
        const char *label;
    } group_tests[] = {
        /*
         * 448 * 448 = 200704 is above the F16 range, but a group scaled
         * by 2^-10, 2 * 200704 * 2^-10 = 392, is not: two groups give
         * C = 784.  [+inf]
         */
        { 2, 1, 0x7E, 0x7A, 0x7A, 0x0000, 0x6220, 0x00,
          "group vfwmmacc e4m3->f16 product above F16" },
        /*
         * Each group adds 2 to 4096, half an ULP: the tie rounds to 4096
         * every time (NX).  [4100 or 4104, exact]  With lambda 1, G must
         * be 1, and the two groups are in two LMUL=1 steps.  Only VLEN
         * 128 has a legal C group for lambda 1.
         */
        { 1, 2, 0x38, 0x7F, 0x7F, 0x6C00, 0x6C00, 0x01,
          "group vfwmmacc e4m3->f16 per LMUL=1 step" },
        { 2, 1, 0x38, 0x7F, 0x7F, 0x6C00, 0x6C00, 0x01,
          "group vfwmmacc e4m3->f16 per group" },
        { 2, 2, 0x38, 0x7F, 0x7F, 0x6C00, 0x6C00, 0x01,
          "group vfwmmacc e4m3->f16 per group, LMUL 2" },
    };
    for (int t = 0; !mxint_only &&
         t < sizeof(group_tests) / sizeof(group_tests[0]); t++) {
        fail |= test_exact_scale(2, 2, group_tests[t].lmul,
                                 group_tests[t].lambda, 0, 1,
                                 group_tests[t].in,
                                 group_tests[t].scale_a,
                                 group_tests[t].scale_b,
                                 group_tests[t].c_init,
                                 group_tests[t].expect,
                                 group_tests[t].expect_fflags, vlenb,
                                 emit_vfwmmacc_mx, group_tests[t].label);
        tests++;
    }

    /*
     * NaN and infinite inputs.  Every A and B input is `in`, every scale is
     * 1.0 and C starts at +0.  A NaN input gives the default NaN of C.
     * The OFP8 NaNs are quiet: E5M2 0x7D, whose leading fraction bit is
     * clear, raises no flag, as E5M2 0x7E and the E4M3 NaN do.  A
     * signaling F16 or BF16 NaN raises NV (0x10).  inf * inf is inf, and
     * inf * 0 is the default NaN with NV.
     */
    static const struct {
        int accum_sew, widening, altfmt, altfmt_ab, in_bytes;
        uint16_t in;
        uint64_t expect, expect_fflags;
        emit_fn emit;
        const char *label;
    } special_in_tests[] = {
        { 4, 4, 0, 1, 1, 0x7D,   0x7FC00000, 0x00, emit_vfqwmmacc_mx,
          "special-in vfqwmmacc e5m2->f32 NaN 0x7D" },
        { 4, 4, 0, 1, 1, 0x7E,   0x7FC00000, 0x00, emit_vfqwmmacc_mx,
          "special-in vfqwmmacc e5m2->f32 NaN 0x7E" },
        { 4, 4, 0, 1, 1, 0xFD,   0x7FC00000, 0x00, emit_vfqwmmacc_mx,
          "special-in vfqwmmacc e5m2->f32 NaN 0xFD" },
        { 2, 2, 0, 1, 1, 0x7D,   0x7E00,     0x00, emit_vfwmmacc_mx,
          "special-in vfwmmacc e5m2->f16 NaN 0x7D" },
        { 8, 8, 0, 1, 1, 0x7D,   0x7FF8000000000000ull, 0x00,
          emit_vf8wmmacc_mx, "special-in vf8wmmacc e5m2->f64 NaN 0x7D" },
        { 4, 4, 0, 0, 1, 0x7F,   0x7FC00000, 0x00, emit_vfqwmmacc_mx,
          "special-in vfqwmmacc e4m3->f32 NaN" },
        { 4, 4, 0, 1, 1, 0x7C,   0x7F800000, 0x00, emit_vfqwmmacc_mx,
          "special-in vfqwmmacc e5m2->f32 inf" },
        { 4, 2, 0, 0, 2, 0x7C01, 0x7FC00000, 0x10, emit_vfwmmacc_mx,
          "special-in vfwmmacc f16->f32 sNaN" },
        { 4, 2, 0, 0, 2, 0x7E00, 0x7FC00000, 0x00, emit_vfwmmacc_mx,
          "special-in vfwmmacc f16->f32 qNaN" },
        { 4, 2, 0, 1, 2, 0x7F81, 0x7FC00000, 0x10, emit_vfwmmacc_mx,
          "special-in vfwmmacc bf16->f32 sNaN" },
        { 4, 2, 0, 0, 2, 0x7C00, 0x7F800000, 0x00, emit_vfwmmacc_mx,
          "special-in vfwmmacc f16->f32 inf" },
    };
    for (int t = 0; !mxint_only &&
         t < sizeof(special_in_tests) / sizeof(special_in_tests[0]); t++) {
        int ab = special_in_tests[t].altfmt_ab;
        /* An F16 C group of lambda 1 is legal only at VLEN 128. */
        int lambda = special_in_tests[t].accum_sew == 2 ? 2 : 1;

        fail |= test_exact_scale_ab(special_in_tests[t].accum_sew,
                                    special_in_tests[t].widening, 1, lambda,
                                    special_in_tests[t].altfmt,
                                    ab, ab, special_in_tests[t].in_bytes,
                                    special_in_tests[t].in,
                                    E8M0_ONE, E8M0_ONE, 0,
                                    special_in_tests[t].expect,
                                    special_in_tests[t].expect_fflags, vlenb,
                                    special_in_tests[t].emit,
                                    special_in_tests[t].label);
        tests++;
    }

    /*
     * A NaN in an OFP8 C.  The inputs are E2M1 1.0 and every scale is 1.0,
     * so C becomes the default NaN of its format whichever zvvm-rnd adds
     * the group to it.  The OFP8 NaNs are quiet, so no flag is raised,
     * including for E5M2 0x7D and 0xFD, whose leading fraction bit is clear.
     */
    static const struct {
        int altfmt;
        uint8_t c_init, expect;
        const char *label;
    } nan_c_tests[] = {
        { 0, 0x7F, 0x7F, "nan-c vfwmmacc e2m1->e4m3 C=0x7F" },
        { 0, 0xFF, 0x7F, "nan-c vfwmmacc e2m1->e4m3 C=0xFF" },
        { 1, 0x7D, 0x7E, "nan-c vfwmmacc e2m1->e5m2 C=0x7D" },
        { 1, 0xFD, 0x7E, "nan-c vfwmmacc e2m1->e5m2 C=0xFD" },
        { 1, 0x7E, 0x7E, "nan-c vfwmmacc e2m1->e5m2 C=0x7E" },
    };
    for (int t = 0; !mxint_only &&
         t < sizeof(nan_c_tests) / sizeof(nan_c_tests[0]); t++) {
        fail |= test_exact_scale(1, 2, 1, 2, nan_c_tests[t].altfmt, 1, 0x22,
                                 E8M0_ONE, E8M0_ONE, nan_c_tests[t].c_init,
                                 nan_c_tests[t].expect, 0, vlenb,
                                 emit_vfwmmacc_mx, nan_c_tests[t].label);
        tests++;
    }

    /* A/B register layout: W > 1, LMUL > 1, K_eff = 64 (two blocks) */
    if (!mxint_only) {
        fail |= test_ab_layout(4, 4, 8, 2, vlenb, IN_E4M3, emit_vfqwmmacc_mx,
                               "layout vfqwmmacc e4m3->f32");
        fail |= test_ab_layout(8, 8, 8, 1, vlenb, IN_E4M3, emit_vf8wmmacc_mx,
                               "layout vf8wmmacc e4m3->f64");
        fail |= test_ab_layout(4, 8, 8, 1, vlenb, IN_E2M1, emit_vf8wmmacc_mx,
                               "layout vf8wmmacc e2m1->f32");
        tests += 3;
    }
    fail |= test_ab_layout(4, 4, 8, 2, vlenb, IN_INT8, emit_vqwmmacc_mx,
                           "layout vfqwimmacc I8->F32");
    fail |= test_ab_layout(8, 8, 8, 1, vlenb, IN_INT8, emit_v8wmmacc_mx,
                           "layout vf8wimmacc I8->F64");
    tests += 2;

    /*
     * Block size 16: W × LMUL ≤ SEW (bits).  test_bs16_legality() picks
     * lambda from VLEN, so that each case has a legal C group and uses two
     * or more 16-element blocks.
     */
    static const struct {
        int accum_sew, widening, lmul;
        enum in_fmt fmt;
        int mxint;              /* also runs in "mxint" mode */
        emit_fn emit;
        const char *label;
    } bs16_tests[] = {
        /* FP: max LMUL = SEW / W */
        { 2, 2, 8, IN_E4M3, 0, emit_vfwmmacc_mx,
          "bs16 vfwmmacc e4m3->f16" },
        { 4, 4, 8, IN_E4M3, 0, emit_vfqwmmacc_mx,
          "bs16 vfqwmmacc e4m3->f32" },
        { 4, 8, 4, IN_E2M1, 0, emit_vf8wmmacc_mx,
          "bs16 vf8wmmacc e2m1->f32" },
        { 4, 8, 8, IN_E2M1, 0, emit_vf8wmmacc_mx,
          "bs16 vf8wmmacc e2m1->f32" },         /* 64 > 32: illegal */
        /* MXINT */
        { 2, 2, 8, IN_INT8, 1, emit_vwmmacc_mx,
          "bs16 vfwimmacc I8->F16" },
        { 4, 4, 8, IN_INT8, 1, emit_vqwmmacc_mx,
          "bs16 vfqwimmacc I8->F32" },
        { 2, 4, 4, IN_INT4, 1, emit_vqwmmacc_mx,
          "bs16 vfqwimmacc I4->F16" },
        { 2, 4, 8, IN_INT4, 1, emit_vqwmmacc_mx,
          "bs16 vfqwimmacc I4->F16" },          /* 32 > 16: illegal */
        { 4, 8, 4, IN_INT4, 1, emit_v8wmmacc_mx,
          "bs16 vf8wimmacc I4->F32" },
        { 4, 8, 8, IN_INT4, 1, emit_v8wmmacc_mx,
          "bs16 vf8wimmacc I4->F32" },          /* 64 > 32: illegal */
    };
    for (int t = 0; t < sizeof(bs16_tests) / sizeof(bs16_tests[0]); t++) {
        if (mxint_only && !bs16_tests[t].mxint) {
            continue;
        }
        fail |= test_bs16_legality(bs16_tests[t].accum_sew,
                                   bs16_tests[t].widening, bs16_tests[t].lmul,
                                   vlenb,
                                   bs16_tests[t].fmt, bs16_tests[t].emit,
                                   bs16_tests[t].label);
        tests++;
    }

    /*
     * A wide F32 -> F64 group sum S with C far below or far above it.
     * With rnd = xct, C is added to S exactly; these sums once ran past
     * the accumulator.  expect[] and expect_fflags[] are indexed xct,
     * rto, frm.
     */
    static const struct {
        uint32_t big;
        uint64_t c_init, expect[3];
        uint64_t expect_fflags[3];
        const char *label;
    } wide_sum_tests[] = {
        /*
         * S = 2^200 + 2^-298, C = 2^-1074.  xct: 2^200.  rto: S rounds
         * to odd, 2^200 + 2^148.  frm: 2^200.  All NX.
         */
        { 0x71800000, 0x0000000000000001ull,
          { 0x4C70000000000000ull, 0x4C70000000000001ull,
            0x4C70000000000000ull }, { 0x01, 0x01, 0x01 },
          "wide sum vfwmmacc f32->f64, C below" },
        /*
         * S = (2^128 - 2^104)^2 + 2^-298, C = 2^350: 2^350, NX.  With
         * xct, C goes in 648 bits above the smallest product.
         */
        { 0x7F7FFFFF, 0x55D0000000000000ull,
          { 0x55D0000000000000ull, 0x55D0000000000000ull,
            0x55D0000000000000ull }, { 0x01, 0x01, 0x01 },
          "wide sum vfwmmacc f32->f64, C above" },
    };
    for (int t = 0; !mxint_only &&
         t < sizeof(wide_sum_tests) / sizeof(wide_sum_tests[0]); t++) {
        fail |= test_wide_sum(wide_sum_tests[t].big,
                              wide_sum_tests[t].c_init,
                              wide_sum_tests[t].expect[rnd],
                              wide_sum_tests[t].expect_fflags[rnd], vlenb,
                              wide_sum_tests[t].label);
        tests++;
    }

    if (fail) {
        printf("FAILED\n");
        return 1;
    }
    printf("PASSED (%d test invocations)\n", tests);
    return 0;
}
