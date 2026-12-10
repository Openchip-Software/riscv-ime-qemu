/*
 * RISC-V translation routines for the Integrated Matrix (Standard) Extension
 *
 * Copyright (c) 2025 VRULL GmbH, opensource@vrull.eu
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms and conditions of the GNU General Public License,
 * version 2 or later, as published by the Free Software Foundation.
 *
 * This program is distributed in the hope it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
 * more details.
 *
 * You should have received a copy of the GNU General Public License along with
 * this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "fpu/softfloat.h"

#include "tcg/vector_internals.h"

/*
 * Generic endianness correction for element offset, dispatched by
 * element size.  On little-endian hosts all H macros are identity.
 */
#define ELEM_H(elemoff, esz)                                            \
    ((esz) == 1 ? H1(elemoff) : (esz) == 2 ? H2(elemoff)              \
                               : (esz) == 4 ? H4(elemoff) : (elemoff))

/*
 * Map a flat tile element index to (register offset, element offset) within
 * a register group.  This implements the spec's tile_reg_idx function:
 *
 *   linesize     = lambda * regmul
 *   line         = flat_idx / linesize
 *   elem_in_line = flat_idx % linesize
 *   regoff       = elem_in_line / lambda
 *   elementoff   = line * lambda + elem_in_line % lambda
 */
static void tile_regoffset(uint32_t flat_idx, uint32_t regmul,
                           uint32_t lambda,
                           uint8_t *regoff, uint16_t *elementoff)
{
    uint32_t linesize     = lambda * regmul;
    uint32_t line         = flat_idx / linesize;
    uint32_t elem_in_line = flat_idx % linesize;

    *regoff     = elem_in_line / lambda;
    *elementoff = line * lambda + elem_in_line % lambda;
}

/*
 * Register and element offset of A[row][k] or B^T[row][k] in an A or B
 * register group. Each register holds lambda * W consecutive K elements of
 * every row, and the registers of the group follow each other along K:
 * register k / (lambda * W), element row * (lambda * W) + k % (lambda * W).
 */
static void tile_ab_regoffset(uint32_t row, uint32_t k, uint32_t lambda,
                              uint32_t widening,
                              uint8_t *regoff, uint16_t *elementoff)
{
    uint32_t per_reg = lambda * widening;

    *regoff     = k / per_reg;
    *elementoff = row * per_reg + k % per_reg;
}

#define GEN_ZVVMM_VMMACC_VV(NAME, TD, T1, T2, TX1, TX2, OP)            \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env,                        \
                  uint32_t desc)                                        \
{                                                                       \
    const uint32_t widening = sizeof(TD) / sizeof(T1);                  \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
                                                                        \
    /* Tile geometry (spec formulas) */                                  \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    /* VL counts B SEW-slots; one B/C column = lambda*LMUL VL units */   \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    /* A from vs1 (bits 19:15), B from vs2 (bits 24:20) */             \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int k = 0; k < k_eff; ++k) {                          \
                /* A[i,k]: row i of the A group */                      \
                tile_ab_regoffset(i, k, lambda, widening,              \
                               &regoff, &elemoff);                      \
                TX1 a = ((T1 *)(vs1 + regoff * vlenb))                  \
                         [ELEM_H(elemoff, sizeof(T1))];                 \
                                                                        \
                /* B[k,j]: row j of the B^T group */                    \
                tile_ab_regoffset(j, k, lambda, widening,              \
                               &regoff, &elemoff);                      \
                TX2 b = ((T2 *)(vs2 + regoff * vlenb))                  \
                         [ELEM_H(elemoff, sizeof(T2))];                 \
                                                                        \
                c_elem = OP(a, b, c_elem);                              \
            }                                                           \
                                                                        \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * GEN_ZVVMM_VFMMACC_VV_MX — like GEN_ZVVMM_VFMMACC_VV but for vm=0
 * (microscaling).  For each output element (i,j) and each block, the
 * combined E8M0 scale pair is read from v0 (16-bit: scale_A=[7:0],
 * scale_B=[15:8]).  Every group of the block is one sub-dot-product of
 * W products (G = 1, psm = 0, rnd = zvvm-rnd):
 *
 *   S = exact sum of the W products of the group, times 2^scale_exp
 *   xct: *c_ptr = round(*c_ptr + S)
 *   rto: *c_ptr = round(*c_ptr + round_to_odd(S))
 *   frm: *c_ptr = round(*c_ptr + round(S))
 *
 * FA, FB: mx_*_to_f64 conversions of the A and B elements.  TS: suffix
 * of the C format (e4m3, e5m2, f16, bf16, f32, f64) that selects the
 * mx_*_TS helpers.
 */
#define GEN_ZVVMM_VFMMACC_VV_MX(NAME, TD, T1, FA, FB, TS)              \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env,                        \
                  uint32_t desc)                                        \
{                                                                       \
    const uint32_t widening = sizeof(TD) / sizeof(T1);                  \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint32_t SEW_bits = 8u << vsew;                               \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
    const uint8_t  bs = FIELD_EX64(env->vtype, VTYPE, BS);             \
    float_status *fs = &env->fp_status;                                 \
    const int rnd = riscv_cpu_cfg(env)->zvvm_rnd;                       \
                                                                        \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    /* R = λ × SEW_bits / pw, pw=16 bits for E8M0 paired scales */     \
    const uint16_t R = lambda * SEW_bits / 16;                          \
    const uint16_t block_size = bs ? 16 : 32;                           \
    const uint16_t S = (k_eff + block_size - 1) / block_size;          \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int s = 0; s < S; ++s) {                               \
                /* Spec separate-pair MX scales:                       \
                 *   pair_A = v0[i*R + s], sA = pair_A[7:0]            \
                 *   pair_B = v0[j*R + s], sB = pair_B[15:8] */         \
                uint32_t sf_a  = (uint32_t)i * R + s;                  \
                uint32_t a_reg = sf_a / (vlenb / 2);                   \
                uint32_t a_off = sf_a % (vlenb / 2);                   \
                uint16_t pa    = ((uint16_t *)(v0 + a_reg * vlenb))    \
                                  [H2(a_off)];                          \
                uint32_t sf_b  = (uint32_t)j * R + s;                  \
                uint32_t b_reg = sf_b / (vlenb / 2);                   \
                uint32_t b_off = sf_b % (vlenb / 2);                   \
                uint16_t pb    = ((uint16_t *)(v0 + b_reg * vlenb))    \
                                  [H2(b_off)];                          \
                /* E8M0 NaN scale: default NaN, stop (spec d561ad54) */ \
                if (mx_scale_is_nan(pa, pb)) {                          \
                    c_elem = mx_nan_##TS(fs);                           \
                    break;                                              \
                }                                                       \
                const int scale_exp = mx_scale_exp(pa, pb);             \
                                                                        \
                /* One group per sub-dot-product of W products */       \
                int k_start = s * block_size;                           \
                int k_end = k_start + block_size;                       \
                if (k_end > k_eff) k_end = k_eff;                      \
                for (int k0 = k_start; k0 < k_end; k0 += widening) {   \
                    uint64_t a[MX_GROUP_MAX], b[MX_GROUP_MAX];          \
                    for (int w = 0; w < widening; ++w) {                \
                        tile_ab_regoffset(i, k0 + w, lambda, widening, \
                                       &regoff, &elemoff);              \
                        a[w] = ((T1 *)(vs1 + regoff * vlenb))           \
                                [ELEM_H(elemoff, sizeof(T1))];          \
                        tile_ab_regoffset(j, k0 + w, lambda, widening, \
                                       &regoff, &elemoff);              \
                        b[w] = ((T1 *)(vs2 + regoff * vlenb))           \
                                [ELEM_H(elemoff, sizeof(T1))];          \
                    }                                                   \
                    c_elem = mx_update_##TS(FA, FB, a, b, widening,     \
                                            scale_exp, c_elem, rnd, fs); \
                }                                                       \
            }                                                           \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * Microscaling 4-bit variant: nibble-packed inputs (E2M1 only; E3M0 reserved).
 * Scales and groups as in GEN_ZVVMM_VFMMACC_VV_MX.
 */
#define GEN_ZVVMM_VFMMACC_VV_MX_4BIT(NAME, TD, EXTA, EXTB, TS)          \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env,                        \
                  uint32_t desc)                                        \
{                                                                       \
    const uint32_t widening = sizeof(TD) * 2; /* SEW bits / 4 bits */   \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint32_t SEW_bits = 8u << vsew;                               \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
    const uint8_t  bs = FIELD_EX64(env->vtype, VTYPE, BS);             \
    float_status *fs = &env->fp_status;                                 \
    const int rnd = riscv_cpu_cfg(env)->zvvm_rnd;                       \
                                                                        \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    const uint16_t R = lambda * SEW_bits / 16;                          \
    const uint16_t block_size = bs ? 16 : 32;                           \
    const uint16_t S = (k_eff + block_size - 1) / block_size;          \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int blk = 0; blk < S; ++blk) {                        \
                /* Spec separate-pair MX scales:                       \
                 *   pair_A = v0[i*R + blk], sA = pair_A[7:0]          \
                 *   pair_B = v0[j*R + blk], sB = pair_B[15:8] */       \
                uint32_t sf_a  = (uint32_t)i * R + blk;                \
                uint32_t a_reg = sf_a / (vlenb / 2);                   \
                uint32_t a_off = sf_a % (vlenb / 2);                   \
                uint16_t pa    = ((uint16_t *)(v0 + a_reg * vlenb))    \
                                  [H2(a_off)];                          \
                uint32_t sf_b  = (uint32_t)j * R + blk;                \
                uint32_t b_reg = sf_b / (vlenb / 2);                   \
                uint32_t b_off = sf_b % (vlenb / 2);                   \
                uint16_t pb    = ((uint16_t *)(v0 + b_reg * vlenb))    \
                                  [H2(b_off)];                          \
                /* E8M0 NaN scale: default NaN, stop (spec d561ad54) */ \
                if (mx_scale_is_nan(pa, pb)) {                          \
                    c_elem = mx_nan_##TS(fs);                           \
                    break;                                              \
                }                                                       \
                const int scale_exp = mx_scale_exp(pa, pb);             \
                                                                        \
                /* One group per sub-dot-product of W products */       \
                int k_start = blk * block_size;                         \
                int k_end = k_start + block_size;                       \
                if (k_end > k_eff) k_end = k_eff;                      \
                for (int k0 = k_start; k0 < k_end; k0 += widening) {   \
                    uint64_t a[MX_GROUP_MAX], b[MX_GROUP_MAX];          \
                    for (int w = 0; w < widening; ++w) {                \
                        a[w] = EXTA(vs1, vlenb, i, k0 + w, lambda,      \
                                    widening);                          \
                        b[w] = EXTB(vs2, vlenb, j, k0 + w, lambda,      \
                                    widening);                          \
                    }                                                   \
                    c_elem = mx_update_##TS(mx_e2m1_to_f64,             \
                                            mx_e2m1_to_f64, a, b,       \
                                            widening, scale_exp,        \
                                            c_elem, rnd, fs);           \
                }                                                       \
            }                                                           \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * Helper: override default_nan_pattern for E4M3 output conversions.
 * The RISC-V default pattern 0x40 maps to E4M3 mantissa=4 (0x7C = 384.0),
 * not NaN (0x7F).  E4M3 NaN requires mantissa=7, which needs pattern 0x70.
 */
static uint8_t float32_to_e4m3_with_nan(float32 v, float_status *fs)
{
    float_status local = *fs;
    local.default_nan_pattern = 0x70;
    uint8_t r = float32_to_float8_e4m3(v, false, &local);
    fs->float_exception_flags |= local.float_exception_flags;
    return r;
}

/*
 * Microscaling (MX) block scales.
 *
 * A paired scale (pa[7:0] for A, pb[15:8] for B) is two E8M0 values.
 * 0xFF is NaN; any other encoding e is the exact power of two 2^(e - 127).
 * The combined scale stays an integer exponent: neither scale nor their
 * product is converted to a floating-point format, so it cannot overflow
 * or underflow and raises no flags.  It is applied exactly to the sum of
 * each group (FP inputs) or block (integer inputs).  The scaled sum of a
 * block of integers is rounded once to the C format and added to C:
 *
 *   C = round(C + round(sum * 2^scale_exp))
 *
 * The scaled sum of a group of FP products updates C as zvvm-rnd
 * selects, see mx_update_*().
 *
 * The helpers below are selected by the C format suffix TS.
 */
static inline bool mx_scale_is_nan(uint16_t pa, uint16_t pb)
{
    return (pa & 0xFF) == 0xFF || (pb >> 8) == 0xFF;
}

static inline int mx_scale_exp(uint16_t pa, uint16_t pb)
{
    return (int)(pa & 0xFF) + (int)(pb >> 8) - 2 * 127;
}

/*
 * A copy of fs with no flags raised, for a step whose flags are dropped
 * or passed on selectively.
 */
static inline void mx_status_begin(float_status *s, const float_status *fs)
{
    *s = *fs;
    set_float_exception_flags(0, s);
}

/* As mx_status_begin(), with round-to-odd. */
static inline void mx_rto_begin(float_status *s, const float_status *fs)
{
    mx_status_begin(s, fs);
    set_float_rounding_mode(float_round_to_odd, s);
}

/*
 * Every element format of the MX forms converts to float64 exactly, so
 * the inputs and C reach the exact sum through softfloat's conversions.
 * A signaling NaN raises NV in s.  The OFP8 NaNs are quiet, but softfloat
 * takes an E5M2 NaN whose leading fraction bit is clear for signaling, so
 * the OFP8 conversions drop their flags; they raise no other.
 */
typedef float64 mx_to_f64_fn(uint64_t v, float_status *s);

static float64 mx_e2m1_to_f64(uint64_t v, float_status *s)
{
    return float16_to_float64(float4_e2m1_to_float16(v, s), true, s);
}

/*
 * The only E4M3 NaN, S.1111.111, is quiet for softfloat unless
 * e4m3_nan_is_snan is set, which this target never does.  The copy keeps
 * E4M3 like E5M2, so that the OFP8 NaN rule is in these two functions.
 */
static float64 mx_e4m3_to_f64(uint64_t v, float_status *s)
{
    float_status q = *s;

    return float8_e4m3_to_float64(v, &q);
}

static float64 mx_e5m2_to_f64(uint64_t v, float_status *s)
{
    float_status q = *s;

    return float8_e5m2_to_float64(v, &q);
}

static float64 mx_f16_to_f64(uint64_t v, float_status *s)
{
    return float16_to_float64(v, true, s);
}

static float64 mx_bf16_to_f64(uint64_t v, float_status *s)
{
    return bfloat16_to_float64(v, s);
}

static float64 mx_f32_to_f64(uint64_t v, float_status *s)
{
    return float32_to_float64(v, s);
}

static float64 mx_f64_to_f64(uint64_t v, float_status *s)
{
    if (float64_is_signaling_nan(v, s)) {
        float_raise(float_flag_invalid, s);
    }
    return v;
}

/* Largest W of a floating-point MX form (vf8wmmacc). */
#define MX_GROUP_MAX 8

enum { MXV_FIN, MXV_INF, MXV_NAN };

typedef struct {
    int cls;            /* MXV_FIN, MXV_INF or MXV_NAN */
    bool sign;
    float128 v;         /* MXV_FIN: the round-to-odd value, or a signed 0 */
} MXSum;

typedef struct {
    int cls;
    bool sign;
    uint64_t hi, lo;    /* MXV_FIN: magnitude hi:lo * 2^e, may be 0 */
    int e;
} MXProd;

/*
 * Decode one element as its sign, its class and, when finite, m * 2^e
 * with m odd or zero.  Of the flags of the conversion, only NV is kept,
 * in *nv.
 */
static void mx_decode(mx_to_f64_fn *to_f64, uint64_t v, int *cls,
                      bool *sign, uint64_t *m, int *e, bool *nv,
                      const float_status *fs)
{
    float_status s;
    uint64_t d, frac;
    int exp;

    mx_status_begin(&s, fs);
    d = float64_val(to_f64(v, &s));
    *nv |= get_float_exception_flags(&s) & float_flag_invalid;

    frac = extract64(d, 0, 52);
    exp = extract64(d, 52, 11);
    *sign = extract64(d, 63, 1);
    if (exp == 0x7ff) {
        *cls = frac ? MXV_NAN : MXV_INF;
        return;
    }
    *cls = MXV_FIN;
    *m = exp ? frac | BIT_ULL(52) : frac;
    *e = (exp ? exp : 1) - 1075;
    if (*m) {
        int tz = ctz64(*m);

        *m >>= tz;
        *e += tz;
    }
}

/*
 * Two's complement accumulator.  W products of F32 span about 560 bits
 * from the smallest to the largest product.  mx_acc_add_c() adds C
 * exactly only when its top bit is at most 116 bits above S and its
 * bottom bit at most 52 bits below S: about 730 bits and a sign bit.
 * mx_acc_add() writes a term into three limbs from bit lo - base (at most
 * 669), so it needs 13 limbs.
 */
#define MX_ACC_LIMBS 13

static void mx_acc_add(uint64_t *acc, const MXProd *p, int shift)
{
    uint64_t t[MX_ACC_LIMBS] = { 0 };
    const int idx = shift / 64, sh = shift % 64;
    uint64_t carry = 0;

    g_assert(shift >= 0 && idx + 2 < MX_ACC_LIMBS);
    t[idx] = p->lo << sh;
    t[idx + 1] = sh ? (p->hi << sh) | (p->lo >> (64 - sh)) : p->hi;
    t[idx + 2] = sh ? p->hi >> (64 - sh) : 0;
    if (p->sign) {
        /* t = -t */
        carry = 1;
        for (int i = 0; i < MX_ACC_LIMBS; i++) {
            t[i] = ~t[i] + carry;
            carry = carry && t[i] == 0;
        }
        carry = 0;
    }
    for (int i = 0; i < MX_ACC_LIMBS; i++) {
        uint64_t s = acc[i] + t[i];
        uint64_t c = s < acc[i];
        acc[i] = s + carry;
        carry = c | (acc[i] < s);
    }
}

static void mx_acc_neg(uint64_t *acc)
{
    uint64_t carry = 1;

    for (int i = 0; i < MX_ACC_LIMBS; i++) {
        acc[i] = ~acc[i] + carry;
        carry = carry && acc[i] == 0;
    }
}

/* Bit index of the leading one of a non-negative accumulator, or -1. */
static int mx_acc_msb(const uint64_t *acc)
{
    for (int i = MX_ACC_LIMBS - 1; i >= 0; i--) {
        if (acc[i]) {
            return i * 64 + 63 - clz64(acc[i]);
        }
    }
    return -1;
}

/* Bit index of the trailing one of a nonzero accumulator. */
static int mx_acc_lsb(const uint64_t *acc)
{
    int i = 0;

    while (!acc[i]) {
        i++;
    }
    return i * 64 + ctz64(acc[i]);
}

static void mx_acc_shl(uint64_t *acc, int n)
{
    const int idx = n / 64, sh = n % 64;

    for (int i = MX_ACC_LIMBS - 1; i >= 0; i--) {
        uint64_t v = i >= idx ? acc[i - idx] << sh : 0;

        if (sh && i > idx) {
            v |= acc[i - idx - 1] >> (64 - sh);
        }
        acc[i] = v;
    }
}

/*
 * Add sign * m * 2^lo exactly to the nonzero sum acc * 2^base (rnd = xct).
 * lo is relative to the scale, like base.
 *
 * When one term is below the 113-bit window of the other, only its sign
 * matters to the round-to-odd value: it is replaced by one bit, 2^4 below
 * that window, which keeps the accumulator small.  That needs the larger
 * term to fit in the window, which C (53 bits) always does, and S does
 * for 8-bit and 4-bit inputs.
 *
 * A wider S (F16, BF16 or F32 products far apart) is a multiple of
 * 2^s_lo, its trailing one.  A C with |C| < 2^s_lo is then replaced by
 * one bit of its sign at 2^(s_lo - 1): S + C and the replacement lie in
 * the same open interval between two multiples of 2^s_lo, and the window
 * of the sum (at least 2^(s_hi - 113) >= 2^s_lo) only sees which interval
 * that is.  Otherwise C overlaps S, or lies at most 116 bits above it,
 * and is added exactly; the accumulator holds that span.
 */
static void mx_acc_add_c(uint64_t *acc, int *base, bool sign, uint64_t m,
                         int lo)
{
    uint64_t mag[MX_ACC_LIMBS];
    MXProd t = { .cls = MXV_FIN, .sign = sign, .lo = m };
    const int hi = lo + 63 - clz64(m);
    const bool s_neg = acc[MX_ACC_LIMBS - 1] >> 63;

    memcpy(mag, acc, sizeof(mag));
    if (s_neg) {
        mx_acc_neg(mag);
    }
    const int s_hi = *base + mx_acc_msb(mag);
    const int s_lo = *base + mx_acc_lsb(mag);

    if (hi > s_hi + 116) {
        /* |S| < 2^(hi - 116) */
        MXProd st = { .cls = MXV_FIN, .sign = s_neg, .lo = 1 };

        memset(acc, 0, sizeof(mag));
        *base = hi - 120;
        mx_acc_add(acc, &st, 0);
        mx_acc_add(acc, &t, lo - *base);
        return;
    }
    if (s_hi > hi + 116 && s_hi - s_lo <= 112) {
        /* |C| < 2^(s_hi - 116) */
        t.lo = 1;
        lo = s_hi - 120;
    } else if (s_hi - s_lo > 112 && hi < s_lo) {
        /* |C| < 2^s_lo */
        t.lo = 1;
        lo = s_lo - 1;
    }
    if (lo < *base) {
        g_assert(s_hi - lo + 2 < MX_ACC_LIMBS * 64);
        mx_acc_shl(acc, *base - lo);
        *base = lo;
    }
    mx_acc_add(acc, &t, lo - *base);
}

/* The 64 bits [pos, pos + 64) of the accumulator; pos may be negative. */
static uint64_t mx_acc_get64(const uint64_t *acc, int pos)
{
    if (pos < 0) {
        return pos <= -64 ? 0 : mx_acc_get64(acc, 0) << -pos;
    }
    const int idx = pos / 64, sh = pos % 64;
    uint64_t r = idx < MX_ACC_LIMBS ? acc[idx] >> sh : 0;

    if (sh && idx + 1 < MX_ACC_LIMBS) {
        r |= acc[idx + 1] << (64 - sh);
    }
    return r;
}

/*
 * Exact group sum (psm = 0) of the floating-point MX forms.
 *
 * A group is one sub-dot-product: the W products a[k] * b[k] of
 * consecutive k.  Each product and their sum are exact; only special
 * values raise a flag (NV for a signaling NaN input, 0 * inf and
 * inf - inf).  The combined E8M0 exponent is then applied exactly, and
 * the value is treated as zvvm-rnd selects (see mx_update_*()).  With
 * rnd = xct, C is one more exact term of the sum (fp_add_internal), so
 * that round(C + S) is the only rounding.
 *
 * The rounding goes through float128: the exact scaled sum is truncated
 * to 113 bits with round-to-odd (a sticky bit in the last place).  113
 * bits are more than 2p + 2 for every C format (p <= 53), so rounding
 * that value to the C format, in any rounding mode, gives the same result
 * and the same flags as rounding the exact value.
 *
 * mx_group_sum() returns the exact sum of the n products a[k] * b[k],
 * times 2^scale_exp.  With fc set (rnd = xct), it adds the C value c,
 * which fc converts.
 */
static MXSum mx_group_sum(mx_to_f64_fn *fa, mx_to_f64_fn *fb,
                          const uint64_t *a, const uint64_t *b, int n,
                          int scale_exp, mx_to_f64_fn *fc, uint64_t c,
                          float_status *fs)
{
    MXProd p[MX_GROUP_MAX];
    MXSum r = { .cls = MXV_FIN };
    bool nv = false;
    int base = INT_MAX;

    g_assert(n >= 1 && n <= MX_GROUP_MAX);

    /* Exact products. */
    for (int k = 0; k < n; k++) {
        int ca, cb, ea = 0, eb = 0;
        bool sa, sb;
        uint64_t ma = 0, mb = 0;

        mx_decode(fa, a[k], &ca, &sa, &ma, &ea, &nv, fs);
        mx_decode(fb, b[k], &cb, &sb, &mb, &eb, &nv, fs);
        p[k].sign = sa ^ sb;
        if (ca == MXV_NAN || cb == MXV_NAN) {
            p[k].cls = MXV_NAN;
        } else if (ca == MXV_INF || cb == MXV_INF) {
            if ((ca == MXV_FIN && ma == 0) || (cb == MXV_FIN && mb == 0)) {
                p[k].cls = MXV_NAN;         /* 0 * inf */
                nv = true;
            } else {
                p[k].cls = MXV_INF;
            }
        } else {
            p[k].cls = MXV_FIN;
            mulu64(&p[k].lo, &p[k].hi, ma, mb);
            p[k].e = ea + eb;
            if ((p[k].hi | p[k].lo) && p[k].e < base) {
                base = p[k].e;
            }
        }
    }

    /*
     * Special values, in increasing k order.  The sum starts from the
     * first product, so a single product keeps its sign, including -0.
     */
    r.cls = p[0].cls;
    r.sign = p[0].sign;
    for (int k = 1; k < n; k++) {
        if (r.cls == MXV_NAN || p[k].cls == MXV_NAN) {
            r.cls = MXV_NAN;
        } else if (r.cls == MXV_INF && p[k].cls == MXV_INF) {
            if (r.sign != p[k].sign) {
                r.cls = MXV_NAN;            /* inf - inf */
                nv = true;
            }
        } else if (p[k].cls == MXV_INF) {
            r.cls = MXV_INF;
            r.sign = p[k].sign;
        }
    }

    /* C + S (fp_add_internal): C is an IEEE 754 operand of the add. */
    int cc = MXV_FIN, ce = 0;
    bool cs = false;
    uint64_t cm = 0;

    if (fc) {
        mx_decode(fc, c, &cc, &cs, &cm, &ce, &nv, fs);
        if (r.cls == MXV_NAN || cc == MXV_NAN) {
            r.cls = MXV_NAN;
        } else if (cc == MXV_INF) {
            if (r.cls == MXV_INF && r.sign != cs) {
                r.cls = MXV_NAN;            /* inf - inf */
                nv = true;
            } else {
                r.cls = MXV_INF;
                r.sign = cs;
            }
        }
    }
    if (nv) {
        float_raise(float_flag_invalid, fs);
    }
    if (r.cls != MXV_FIN) {
        return r;
    }

    /* Finite: sum the products exactly. */
    uint64_t acc[MX_ACC_LIMBS] = { 0 };
    bool zero_sign = p[0].sign, zeros_agree = true;

    for (int k = 0; k < n; k++) {
        zeros_agree &= p[k].sign == zero_sign;
        if (p[k].hi | p[k].lo) {
            mx_acc_add(acc, &p[k], p[k].e - base);
        }
    }

    /*
     * An exact zero keeps the sign of zero terms that all have the same
     * sign; otherwise it is +0, or -0 when rounding down (IEEE 754 6.3).
     */
    const bool rdn = get_float_rounding_mode(fs) == float_round_down;
    bool z_sign = zeros_agree ? zero_sign : rdn;

    if (fc && cm) {
        /* Nonzero C: C + S is zero only if they cancel. */
        if (mx_acc_msb(acc) < 0) {
            base = ce - scale_exp;
            mx_acc_add(acc, &(MXProd){ .sign = cs, .lo = cm }, 0);
        } else {
            mx_acc_add_c(acc, &base, cs, cm, ce - scale_exp);
        }
        z_sign = rdn;
    } else if (fc && cs != z_sign) {
        z_sign = rdn;                       /* zero C of the other sign */
    }

    r.sign = acc[MX_ACC_LIMBS - 1] >> 63;
    if (r.sign) {
        mx_acc_neg(acc);
    }

    const int msb = mx_acc_msb(acc);
    if (msb < 0) {
        r.sign = z_sign;
        r.v = make_float128((uint64_t)r.sign << 63, 0);
        return r;
    }

    /* Leading one at bit msb; keep 113 bits, round to odd. */
    const int lo_pos = msb - 112;
    const int biased = msb + base + scale_exp + 0x3fff;
    uint64_t frac_lo = mx_acc_get64(acc, lo_pos);
    uint64_t frac_hi = mx_acc_get64(acc, lo_pos + 64) & MAKE_64BIT_MASK(0, 48);
    bool sticky = false;

    for (int i = 0; i < lo_pos / 64 && !sticky; i++) {
        sticky = acc[i] != 0;
    }
    if (lo_pos > 0 && lo_pos % 64) {
        sticky |= extract64(acc[lo_pos / 64], 0, lo_pos % 64) != 0;
    }
    g_assert(biased > 0 && biased < 0x7fff);
    r.v = make_float128((uint64_t)r.sign << 63 | (uint64_t)biased << 48 |
                        frac_hi, frac_lo | sticky);
    return r;
}

/*
 * The finite sum as a float64 with round-to-odd, for C formats narrower
 * than F64.  The value is inside the float64 range (W products of at most
 * F32 inputs, scaled by at most 2^254), and 53 >= 2p + 2 for those
 * formats.  The intermediate rounding raises no flags.
 */
static float64 mx_sum_to_f64_rto(const MXSum *s, float_status *fs)
{
    float_status rto;

    if (s->cls == MXV_INF) {
        return float64_set_sign(float64_infinity, s->sign);
    }
    mx_rto_begin(&rto, fs);
    return float128_to_float64(s->v, &rto);
}

/* There is no conversion from float64 to OFP8: go through float32. */
static float32 mx_f64_to_f32_rto(float64 v, float_status *fs)
{
    float_status rto;

    mx_rto_begin(&rto, fs);
    return float64_to_float32(v, &rto);
}

/* round(v) to the C format with fs, from a round-to-odd float64. */
#define MX_FROM_F64_E4M3(v, fs) \
    float32_to_e4m3_with_nan(mx_f64_to_f32_rto(v, fs), fs)
#define MX_FROM_F64_E5M2(v, fs) \
    float32_to_float8_e5m2(mx_f64_to_f32_rto(v, fs), false, fs)
#define MX_FROM_F64_F16(v, fs)   float64_to_float16(v, true, fs)
#define MX_FROM_F64_BF16(v, fs)  float64_to_bfloat16(v, fs)
#define MX_FROM_F64_F32(v, fs)   float64_to_float32(v, fs)

/*
 * mx_nan_TS:   the default NaN of C format TS, for an E8M0 NaN scale.
 * mx_round_TS: round(S) to C format TS, in the rounding mode of fs.
 */
#define GEN_MX_NAN(TS, TD, FROM_F64)                                    \
static inline TD mx_nan_##TS(float_status *fs)                          \
{                                                                       \
    return FROM_F64(float64_default_nan(fs), fs);                       \
}

#define GEN_MX_ROUND(TS, TD, FROM_F64)                                  \
static inline TD mx_round_##TS(const MXSum *s, float_status *fs)        \
{                                                                       \
    if (s->cls == MXV_NAN) {                                            \
        return mx_nan_##TS(fs);                                         \
    }                                                                   \
    return FROM_F64(mx_sum_to_f64_rto(s, fs), fs);                      \
}

GEN_MX_NAN(e4m3, uint8_t, MX_FROM_F64_E4M3)
GEN_MX_NAN(e5m2, uint8_t, MX_FROM_F64_E5M2)
GEN_MX_NAN(f16, uint16_t, MX_FROM_F64_F16)
GEN_MX_NAN(bf16, uint16_t, MX_FROM_F64_BF16)
GEN_MX_NAN(f32, uint32_t, MX_FROM_F64_F32)

GEN_MX_ROUND(e4m3, uint8_t, MX_FROM_F64_E4M3)
GEN_MX_ROUND(e5m2, uint8_t, MX_FROM_F64_E5M2)
GEN_MX_ROUND(f16, uint16_t, MX_FROM_F64_F16)
GEN_MX_ROUND(bf16, uint16_t, MX_FROM_F64_BF16)
GEN_MX_ROUND(f32, uint32_t, MX_FROM_F64_F32)

/* F64 C: the round-to-odd value is the float128 itself. */
static inline uint64_t mx_nan_f64(float_status *fs)
{
    return float64_default_nan(fs);
}

static inline uint64_t mx_round_f64(const MXSum *s, float_status *fs)
{
    if (s->cls == MXV_NAN) {
        return mx_nan_f64(fs);
    }
    if (s->cls == MXV_INF) {
        return float64_set_sign(float64_infinity, s->sign);
    }
    return float128_to_float64(s->v, fs);
}

/*
 * round(c + s) for an OFP8 C.  OFP8 has no add, and s * 1.0 is exact.
 * A NaN C gives the default NaN.  C is classified by the same conversion
 * as the inputs: float8_e5m2_muladd() would raise NV for an E5M2 NaN C
 * whose leading fraction bit is clear, but the OFP8 NaNs are quiet.  s is
 * never a signaling NaN: it is a rounded group sum.
 */
#define MX_ONE_E4M3  0x38
#define MX_ONE_E5M2  0x3C

static inline uint8_t mx_ofp8_add_e4m3(uint8_t c, uint8_t s, float_status *fs)
{
    if (float64_is_any_nan(mx_e4m3_to_f64(c, fs))) {
        return mx_nan_e4m3(fs);
    }
    return float8_e4m3_muladd(s, MX_ONE_E4M3, c, 0, fs);
}

static inline uint8_t mx_ofp8_add_e5m2(uint8_t c, uint8_t s, float_status *fs)
{
    if (float64_is_any_nan(mx_e5m2_to_f64(c, fs))) {
        return mx_nan_e5m2(fs);
    }
    return float8_e5m2_muladd(s, MX_ONE_E5M2, c, 0, fs);
}

/*
 * The update of C by one group, as zvvm-rnd selects:
 *
 *   xct: C = round(C + S)                   one rounding, with frm
 *   rto: C = round(C + round_to_odd(S))
 *   frm: C = round(C + round(S))
 *
 * round_to_odd(S) raises the flags of that conversion; it overflows to
 * the largest finite value (E4M3: NaN, as every E4M3 overflow).
 *
 * TO_F64 converts an element of C format TS.  ADD is the function that
 * computes round(c + s) in that format; mx_add_TS() calls it, and so do
 * the MXINT helpers.
 */
#define GEN_MX_UPDATE(TS, TD, TO_F64, ADD)                              \
static inline TD mx_add_##TS(TD c, TD s, float_status *fs)              \
{                                                                       \
    return ADD(c, s, fs);                                               \
}                                                                       \
                                                                        \
static inline TD mx_round_rto_##TS(const MXSum *s, float_status *fs)    \
{                                                                       \
    float_status rto;                                                   \
    TD r;                                                               \
                                                                        \
    mx_rto_begin(&rto, fs);                                             \
    r = mx_round_##TS(s, &rto);                                         \
    float_raise(get_float_exception_flags(&rto), fs);                   \
    return r;                                                           \
}                                                                       \
                                                                        \
static inline TD mx_update_##TS(mx_to_f64_fn *fa, mx_to_f64_fn *fb,     \
                                const uint64_t *a, const uint64_t *b,   \
                                int n, int scale_exp, TD c, int rnd,    \
                                float_status *fs)                       \
{                                                                       \
    MXSum sum;                                                          \
                                                                        \
    if (rnd == ZVVM_RND_XCT) {                                          \
        sum = mx_group_sum(fa, fb, a, b, n, scale_exp, TO_F64, c, fs);  \
        return mx_round_##TS(&sum, fs);                                 \
    }                                                                   \
    sum = mx_group_sum(fa, fb, a, b, n, scale_exp, NULL, 0, fs);        \
    return mx_add_##TS(c, rnd == ZVVM_RND_RTO ?                         \
                          mx_round_rto_##TS(&sum, fs) :                 \
                          mx_round_##TS(&sum, fs), fs);                 \
}

GEN_MX_UPDATE(e4m3, uint8_t, mx_e4m3_to_f64, mx_ofp8_add_e4m3)
GEN_MX_UPDATE(e5m2, uint8_t, mx_e5m2_to_f64, mx_ofp8_add_e5m2)
GEN_MX_UPDATE(f16, uint16_t, mx_f16_to_f64, float16_add)
GEN_MX_UPDATE(bf16, uint16_t, mx_bf16_to_f64, bfloat16_add)
GEN_MX_UPDATE(f32, uint32_t, mx_f32_to_f64, float32_add)
GEN_MX_UPDATE(f64, uint64_t, mx_f64_to_f64, float64_add)

/* MXINT: round(ip * 2^e) to the C format from the exact integer sum. */
#define GEN_MX_FROM_INT(TS, TD, F)                                      \
static inline TD mx_from_int_##TS(int64_t ip, int e, float_status *fs)  \
{                                                                       \
    return int64_to_##F##_scalbn(ip, e, fs);                            \
}

GEN_MX_FROM_INT(f16, uint16_t, float16)
GEN_MX_FROM_INT(bf16, uint16_t, bfloat16)
GEN_MX_FROM_INT(f32, uint32_t, float32)
GEN_MX_FROM_INT(f64, uint64_t, float64)

/*
 * GEN_ZVVMM_VFIMMACC_VV — MXINT: byte-aligned integer inputs, FP accumulator,
 * E8M0 microscaled (vm=0, ext_zvvfmmmx).  For each output element (i,j):
 *
 *   ip = 0; for k: ip += (INT_ACC)a[k] * (INT_ACC)b[k]  (exact integer)
 *   *c = mx_add_TS(*c, mx_from_int_TS(ip, scale_exp, fs), fs)
 *
 * The exact integer block sum is scaled and rounded to TD in one step.
 */
#define GEN_ZVVMM_VFIMMACC_VV(NAME, TD, TA, TB, INT_ACC, TS)            \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env, uint32_t desc)         \
{                                                                       \
    const uint32_t widening = sizeof(TD) / sizeof(TA);                  \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint32_t SEW_bits = 8u << vsew;                               \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
    const uint8_t  bs = FIELD_EX64(env->vtype, VTYPE, BS);             \
    float_status *fs = &env->fp_status;                                 \
                                                                        \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    const uint16_t R = lambda * SEW_bits / 16;                          \
    const uint16_t block_size = bs ? 16 : 32;                           \
    const uint16_t S = (k_eff + block_size - 1) / block_size;          \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int blk = 0; blk < S; ++blk) {                        \
                /* Spec separate-pair MX scales:                       \
                 *   pair_A = v0[i*R + blk], sA = pair_A[7:0]          \
                 *   pair_B = v0[j*R + blk], sB = pair_B[15:8] */       \
                uint32_t sf_a  = (uint32_t)i * R + blk;                \
                uint32_t a_reg = sf_a / (vlenb / 2);                   \
                uint32_t a_off = sf_a % (vlenb / 2);                   \
                uint16_t pa    = ((uint16_t *)(v0 + a_reg * vlenb))    \
                                  [H2(a_off)];                          \
                uint32_t sf_b  = (uint32_t)j * R + blk;                \
                uint32_t b_reg = sf_b / (vlenb / 2);                   \
                uint32_t b_off = sf_b % (vlenb / 2);                   \
                uint16_t pb    = ((uint16_t *)(v0 + b_reg * vlenb))    \
                                  [H2(b_off)];                          \
                /* E8M0 NaN scale: default NaN, stop (spec d561ad54) */ \
                if (mx_scale_is_nan(pa, pb)) {                          \
                    c_elem = mx_nan_##TS(fs);                           \
                    break;                                              \
                }                                                       \
                const int scale_exp = mx_scale_exp(pa, pb);             \
                                                                        \
                /* Block integer inner product */                       \
                INT_ACC ip = 0;                                         \
                int k_start = blk * block_size;                         \
                int k_end = k_start + block_size;                       \
                if (k_end > k_eff) k_end = k_eff;                      \
                for (int k = k_start; k < k_end; ++k) {                \
                    tile_ab_regoffset(i, k, lambda, widening,          \
                                   &regoff, &elemoff);                  \
                    TA a_elem = ((TA *)(vs1 + regoff * vlenb))          \
                                 [ELEM_H(elemoff, sizeof(TA))];         \
                                                                        \
                    tile_ab_regoffset(j, k, lambda, widening,          \
                                   &regoff, &elemoff);                  \
                    TB b_elem = ((TB *)(vs2 + regoff * vlenb))          \
                                 [ELEM_H(elemoff, sizeof(TB))];         \
                                                                        \
                    ip += (INT_ACC)a_elem * (INT_ACC)b_elem;           \
                }                                                       \
                                                                        \
                /* Scale the exact sum, round to TD, then add to C */  \
                c_elem = mx_add_##TS(c_elem,                            \
                             mx_from_int_##TS((int64_t)ip, scale_exp,   \
                                              fs), fs);                 \
            }                                                           \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * GEN_ZVVMM_VFIMMACC_VV_4BIT — MXINT nibble-packed integer inputs, FP acc.
 * EXTA/EXTB return INT_ACC directly; returns signed or unsigned int32/uint32.
 */
#define GEN_ZVVMM_VFIMMACC_VV_4BIT(NAME, TD, INT_ACC,                   \
                                    EXTA, EXTB, TS)                      \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env, uint32_t desc)         \
{                                                                       \
    const uint32_t widening = sizeof(TD) * 2; /* SEW bits / 4 bits */   \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint32_t SEW_bits = 8u << vsew;                               \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
    const uint8_t  bs = FIELD_EX64(env->vtype, VTYPE, BS);             \
    float_status *fs = &env->fp_status;                                 \
                                                                        \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    const uint16_t R = lambda * SEW_bits / 16;                          \
    const uint16_t block_size = bs ? 16 : 32;                           \
    const uint16_t S = (k_eff + block_size - 1) / block_size;          \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int blk = 0; blk < S; ++blk) {                        \
                /* Spec separate-pair MX scales:                       \
                 *   pair_A = v0[i*R + blk], sA = pair_A[7:0]          \
                 *   pair_B = v0[j*R + blk], sB = pair_B[15:8] */       \
                uint32_t sf_a  = (uint32_t)i * R + blk;                \
                uint32_t a_reg = sf_a / (vlenb / 2);                   \
                uint32_t a_off = sf_a % (vlenb / 2);                   \
                uint16_t pa    = ((uint16_t *)(v0 + a_reg * vlenb))    \
                                  [H2(a_off)];                          \
                uint32_t sf_b  = (uint32_t)j * R + blk;                \
                uint32_t b_reg = sf_b / (vlenb / 2);                   \
                uint32_t b_off = sf_b % (vlenb / 2);                   \
                uint16_t pb    = ((uint16_t *)(v0 + b_reg * vlenb))    \
                                  [H2(b_off)];                          \
                /* E8M0 NaN scale: default NaN, stop (spec d561ad54) */ \
                if (mx_scale_is_nan(pa, pb)) {                          \
                    c_elem = mx_nan_##TS(fs);                           \
                    break;                                              \
                }                                                       \
                const int scale_exp = mx_scale_exp(pa, pb);             \
                                                                        \
                /* Block integer inner product from nibble inputs */    \
                INT_ACC ip = 0;                                         \
                int k_start = blk * block_size;                         \
                int k_end = k_start + block_size;                       \
                if (k_end > k_eff) k_end = k_eff;                      \
                for (int k = k_start; k < k_end; ++k) {                \
                    INT_ACC a_elem = (INT_ACC)EXTA(vs1, vlenb,          \
                        i, k, lambda, widening);                        \
                    INT_ACC b_elem = (INT_ACC)EXTB(vs2, vlenb,          \
                        j, k, lambda, widening);                        \
                    ip += a_elem * b_elem;                              \
                }                                                       \
                                                                        \
                /* Scale the exact sum, round to TD, then add to C */  \
                c_elem = mx_add_##TS(c_elem,                            \
                             mx_from_int_##TS((int64_t)ip, scale_exp,   \
                                              fs), fs);                 \
            }                                                           \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

#define GEN_ZVVMM_VFMMACC_VV(NAME, TD, T1, T2, TX1, TX2, OP)           \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env,                        \
                  uint32_t desc)                                        \
{                                                                       \
    const uint32_t widening = sizeof(TD) / sizeof(T1);                  \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
    float_status *fs = &env->fp_status;                                 \
                                                                        \
    /* Tile geometry (spec formulas) */                                  \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    /* VL counts B SEW-slots; one B/C column = lambda*LMUL VL units */   \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    /* A from vs1 (bits 19:15), B from vs2 (bits 24:20) */             \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int k = 0; k < k_eff; ++k) {                          \
                /* A[i,k]: row i of the A group */                      \
                tile_ab_regoffset(i, k, lambda, widening,              \
                               &regoff, &elemoff);                      \
                TX1 a = ((T1 *)(vs1 + regoff * vlenb))                  \
                         [ELEM_H(elemoff, sizeof(T1))];                 \
                                                                        \
                /* B[k,j]: row j of the B^T group */                    \
                tile_ab_regoffset(j, k, lambda, widening,              \
                               &regoff, &elemoff);                      \
                TX2 b = ((T2 *)(vs2 + regoff * vlenb))                  \
                         [ELEM_H(elemoff, sizeof(T2))];                 \
                                                                        \
                c_elem = OP(a, b, c_elem, fs);                          \
            }                                                           \
                                                                        \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * Extract a raw 4-bit nibble from a tile in the register group.
 * Sub-byte elements are packed two per byte in little-endian nibble order:
 *   even element (2n) in lower nibble [3:0], odd (2n+1) in upper nibble [7:4].
 *
 * tile_reg_idx is applied at 4-bit element granularity; the resulting element
 * offset is then split into byte position and nibble selector.
 */
static uint8_t tile_extract_nibble(void *base, uint16_t vlenb,
                                   uint32_t row, uint32_t k,
                                   uint32_t lambda, uint32_t widening)
{
    uint8_t  regoff;
    uint16_t elemoff;

    tile_ab_regoffset(row, k, lambda, widening, &regoff, &elemoff);
    uint16_t byteoff = elemoff / 2;
    uint8_t  nibble  = elemoff % 2;

    uint8_t byte_val = *(uint8_t *)(base + regoff * vlenb + byteoff);
    return nibble ? (byte_val >> 4) : (byte_val & 0xf);
}

/* Extract a signed 4-bit integer (sign-extended). */
static int32_t tile_extract_int4(void *base, uint16_t vlenb,
                                 uint32_t row, uint32_t k,
                                 uint32_t lambda, uint32_t widening)
{
    uint8_t raw = tile_extract_nibble(base, vlenb, row, k, lambda, widening);
    return (int8_t)((raw ^ 0x8) - 0x8);
}

/* Extract an unsigned 4-bit integer (zero-extended). */
static uint32_t tile_extract_uint4(void *base, uint16_t vlenb,
                                    uint32_t row, uint32_t k,
                                    uint32_t lambda, uint32_t widening)
{
    return tile_extract_nibble(base, vlenb, row, k, lambda, widening);
}

#define GEN_ZVVMM_VMMACC_VV_4BIT(NAME, TD, TEXTA, TEXTB, EXTA, EXTB, OP) \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env,                        \
                  uint32_t desc)                                        \
{                                                                       \
    const uint32_t widening = sizeof(TD) * 2; /* SEW bits / 4 bits */   \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
                                                                        \
    /* Tile geometry (spec formulas) */                                  \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    /* VL counts B SEW-slots; one B/C column = lambda*LMUL VL units */   \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    /* A from vs1 (bits 19:15), B from vs2 (bits 24:20) */             \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int k = 0; k < k_eff; ++k) {                          \
                /* A[i,k]: row i of the A group */                      \
                TEXTA a = EXTA(vs1, vlenb,                              \
                    i, k, lambda, widening);                            \
                                                                        \
                /* B[k,j]: row j of the B^T group */                    \
                TEXTB b = EXTB(vs2, vlenb,                              \
                    j, k, lambda, widening);                            \
                                                                        \
                c_elem = OP(a, b, c_elem);                              \
            }                                                           \
                                                                        \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

#define DO_MACC(N, M, D) (M * N + D)

/* (TD, T1, T2, TX1, TX2) */
/* TODO: when merging into vector_helper.c, the following are duplicates */
#define OP_SSS_B int8_t, int8_t, int8_t, int8_t, int8_t
#define OP_SSS_H int16_t, int16_t, int16_t, int16_t, int16_t
#define OP_SSS_W int32_t, int32_t, int32_t, int32_t, int32_t
#define OP_SSS_D int64_t, int64_t, int64_t, int64_t, int64_t
#define WOP_SSS_B int16_t, int8_t, int8_t, int16_t, int16_t
#define WOP_SSS_H int32_t, int16_t, int16_t, int32_t, int32_t
#define WOP_SSS_W int64_t, int32_t, int32_t, int64_t, int64_t
/* signed A x unsigned B (TD, T1, T2, TX1, TX2) */
#define OP_SSU_B int8_t, int8_t, uint8_t, int8_t, uint8_t
#define OP_SSU_H int16_t, int16_t, uint16_t, int16_t, uint16_t
#define OP_SSU_W int32_t, int32_t, uint32_t, int32_t, uint32_t
#define OP_SSU_D int64_t, int64_t, uint64_t, int64_t, uint64_t
/* unsigned A x signed B */
#define OP_SUS_B int8_t, uint8_t, int8_t, uint8_t, int8_t
#define OP_SUS_H int16_t, uint16_t, int16_t, uint16_t, int16_t
#define OP_SUS_W int32_t, uint32_t, int32_t, uint32_t, int32_t
#define OP_SUS_D int64_t, uint64_t, int64_t, uint64_t, int64_t
/* widening: signed A x unsigned B */
#define WOP_SSU_B int16_t, int8_t, uint8_t, int16_t, uint16_t
#define WOP_SSU_H int32_t, int16_t, uint16_t, int32_t, uint32_t
#define WOP_SSU_W int64_t, int32_t, uint32_t, int64_t, uint64_t
/* widening: unsigned A x signed B */
#define WOP_SUS_B int16_t, uint8_t, int8_t, uint16_t, int16_t
#define WOP_SUS_H int32_t, uint16_t, int16_t, uint32_t, int32_t
#define WOP_SUS_W int64_t, uint32_t, int32_t, uint64_t, int64_t
/* TODO: when merging into vector_helper.c, the following are new */
#define QWOP_SSS_H int32_t, int8_t, int8_t, int32_t, int32_t
#define QWOP_SSS_W int64_t, int16_t, int16_t, int64_t, int64_t
#define QWOP_UUU_B uint32_t, uint8_t, uint8_t, uint32_t, uint32_t
#define QWOP_UUU_H uint64_t, uint16_t, uint16_t, uint64_t, uint64_t
/* quad-widening: signed A x unsigned B */
#define QWOP_SSU_H int32_t, int8_t, uint8_t, int32_t, uint32_t
#define QWOP_SSU_W int64_t, int16_t, uint16_t, int64_t, uint64_t
/* quad-widening: unsigned A x signed B */
#define QWOP_SUS_H int32_t, uint8_t, int8_t, uint32_t, int32_t
#define QWOP_SUS_W int64_t, uint16_t, int16_t, uint64_t, int64_t

/* octet-widening (W=8): int8 -> int64 */
#define O8WOP_SSS_D int64_t, int8_t,  int8_t,  int64_t,  int64_t
#define O8WOP_UUU_D int64_t, uint8_t, uint8_t, uint64_t, uint64_t
#define O8WOP_SSU_D int64_t, int8_t,  uint8_t, int64_t,  uint64_t
#define O8WOP_SUS_D int64_t, uint8_t, int8_t,  uint64_t, int64_t

/* signed x signed */
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_b, OP_SSS_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_h, OP_SSS_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_w, OP_SSS_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_d, OP_SSS_D, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_h, WOP_SSS_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_w, WOP_SSS_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_d, WOP_SSS_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_w, QWOP_SSS_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_d, QWOP_SSS_W, DO_MACC)

/* unsigned x unsigned */
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_b_u, OP_UUU_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_h_u, OP_UUU_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_w_u, OP_UUU_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_d_u, OP_UUU_D, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_h_u, WOP_UUU_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_w_u, WOP_UUU_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_d_u, WOP_UUU_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_w_u, QWOP_UUU_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_d_u, QWOP_UUU_H, DO_MACC)

/* signed A x unsigned B */
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_b_su, OP_SSU_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_h_su, OP_SSU_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_w_su, OP_SSU_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_d_su, OP_SSU_D, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_h_su, WOP_SSU_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_w_su, WOP_SSU_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_d_su, WOP_SSU_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_w_su, QWOP_SSU_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_d_su, QWOP_SSU_W, DO_MACC)

/* unsigned A x signed B */
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_b_us, OP_SUS_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_h_us, OP_SUS_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_w_us, OP_SUS_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vmmacc_vv_d_us, OP_SUS_D, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_h_us, WOP_SUS_B, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_w_us, WOP_SUS_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vwmmacc_vv_d_us, WOP_SUS_W, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_w_us, QWOP_SUS_H, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, vqmmacc_vv_d_us, QWOP_SUS_W, DO_MACC)

/* Int4 variants: 4-bit integer inputs packed two per byte */
/* signed x signed */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vwmmacc_vv_b, int8_t,
        int32_t, int32_t, tile_extract_int4, tile_extract_int4, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vqmmacc_vv_h, int16_t,
        int32_t, int32_t, tile_extract_int4, tile_extract_int4, DO_MACC)
/* unsigned x unsigned */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vwmmacc_vv_b_u, uint8_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vqmmacc_vv_h_u, uint16_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, DO_MACC)
/* signed A x unsigned B */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vwmmacc_vv_b_su, int8_t,
        int32_t, uint32_t, tile_extract_int4, tile_extract_uint4, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vqmmacc_vv_h_su, int16_t,
        int32_t, uint32_t, tile_extract_int4, tile_extract_uint4, DO_MACC)
/* unsigned A x signed B */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vwmmacc_vv_b_us, int8_t,
        uint32_t, int32_t, tile_extract_uint4, tile_extract_int4, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, vqmmacc_vv_h_us, int16_t,
        uint32_t, int32_t, tile_extract_uint4, tile_extract_int4, DO_MACC)

/* Octet-widening (W=8) Int4→Int32: 4-bit inputs, 32-bit accumulator */
/* signed x signed */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, v8wmmacc_vv_w, int32_t,
        int32_t, int32_t, tile_extract_int4, tile_extract_int4, DO_MACC)
/* unsigned x unsigned */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, v8wmmacc_vv_w_u, uint32_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, DO_MACC)
/* signed A x unsigned B */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, v8wmmacc_vv_w_su, int32_t,
        int32_t, uint32_t, tile_extract_int4, tile_extract_uint4, DO_MACC)
/* unsigned A x signed B */
RVVCALL(GEN_ZVVMM_VMMACC_VV_4BIT, v8wmmacc_vv_w_us, int32_t,
        uint32_t, int32_t, tile_extract_uint4, tile_extract_int4, DO_MACC)

/* Octet-widening (W=8) Int8→Int64: byte-aligned inputs, 64-bit accumulator */
RVVCALL(GEN_ZVVMM_VMMACC_VV, v8wmmacc_vv_d, O8WOP_SSS_D, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, v8wmmacc_vv_d_u, O8WOP_UUU_D, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, v8wmmacc_vv_d_su, O8WOP_SSU_D, DO_MACC)
RVVCALL(GEN_ZVVMM_VMMACC_VV, v8wmmacc_vv_d_us, O8WOP_SUS_D, DO_MACC)

/*
 * 4-bit FP MACC: sub-byte elements packed two per byte in little-endian
 * nibble order (same layout as Int4).  The OP callback takes float_status *.
 */
#define GEN_ZVVMM_VFMMACC_VV_4BIT(NAME, TD, TEXTA, TEXTB, EXTA, EXTB, OP) \
    void HELPER(NAME)(void *vd, void *v0, void *vs1,                    \
                  void *vs2, CPURISCVState *env,                        \
                  uint32_t desc)                                        \
{                                                                       \
    const uint32_t widening = sizeof(TD) * 2; /* SEW bits / 4 bits */   \
    const uint16_t vlenb = riscv_cpu_cfg(env)->vlenb;                   \
    const uint8_t  vsew = FIELD_EX64(env->vtype, VTYPE, VSEW);         \
    const uint8_t  sewb = 1 << vsew;                                    \
    const uint8_t  vlambda = vext_vlambda(desc);                        \
    if (vlambda == 0)                                                   \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
    const uint8_t  lambda = 1 << (vlambda - 1);                         \
    const uint8_t  lmul = 1 << vext_lmul(desc);                        \
    float_status *fs = &env->fp_status;                                 \
                                                                        \
    /* Tile geometry (spec formulas) */                                  \
    const uint16_t k_eff = lambda * lmul * widening;                    \
    const uint16_t M = vlenb / (sewb * lambda);                         \
    const uint16_t mul_c = vlenb / (sewb * lambda * lambda);            \
    const uint16_t vl_div = lambda * lmul;                              \
    uint32_t vl = env->vl;                                              \
                                                                        \
    /* VL counts B SEW-slots; one B/C column = lambda*LMUL VL units */   \
    if (vl % vl_div)                                                    \
        riscv_raise_exception(env, RISCV_EXCP_ILLEGAL_INST, GETPC());   \
                                                                        \
    const uint16_t N = vl / vl_div;                                     \
                                                                        \
    /* A from vs1 (bits 19:15), B from vs2 (bits 24:20) */             \
    for (int j = 0; j < N; ++j) {                                       \
        for (int i = 0; i < M; ++i) {                                   \
            uint8_t regoff;                                             \
            uint16_t elemoff;                                           \
                                                                        \
            /* C[i,j]: row-major, flat = i * M + j (N_max = M) */       \
            tile_regoffset(i * M + j, mul_c, lambda,                   \
                           &regoff, &elemoff);                          \
            TD *c_elem_ptr = &((TD *)(vd + regoff * vlenb))            \
                              [ELEM_H(elemoff, sizeof(TD))];            \
            TD c_elem = *c_elem_ptr;                                    \
                                                                        \
            for (int k = 0; k < k_eff; ++k) {                          \
                /* A[i,k]: row i of the A group */                      \
                TEXTA a = EXTA(vs1, vlenb,                              \
                    i, k, lambda, widening);                            \
                                                                        \
                /* B[k,j]: row j of the B^T group */                    \
                TEXTB b = EXTB(vs2, vlenb,                              \
                    j, k, lambda, widening);                            \
                                                                        \
                c_elem = OP(a, b, c_elem, fs);                          \
            }                                                           \
                                                                        \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/* Vector Single-Width Floating-Point Fused Multiply-Add Instructions */
/*
 * E4M3 muladd needs default_nan_pattern=0x70 so that the default NaN
 * packs to 0x7F (the only E4M3 NaN encoding).  The RISC-V default
 * pattern 0x40 produces 0x7C (a normal value) in E4M3, which silently
 * converts NaN to a finite number.
 */
static float8_e4m3 fmacc8_e4m3(uint8_t a, uint8_t b, uint8_t d,
                                float_status *fs)
{
    float_status local = *fs;
    local.default_nan_pattern = 0x70;
    uint8_t r = float8_e4m3_muladd(a, b, d, 0, &local);
    fs->float_exception_flags |= local.float_exception_flags;
    return r;
}

static float8_e5m2 fmacc8_e5m2(uint8_t a, uint8_t b, uint8_t d,
                                float_status *fs)
{
    return float8_e5m2_muladd(a, b, d, 0, fs);
}

/* Cross-format: E4M3 inputs, E5M2 accumulator */
static uint8_t fmacc8_e4m3_to_e5m2(uint8_t a, uint8_t b, uint8_t d,
                                     float_status *fs)
{
    return float32_to_float8_e5m2(
        float32_muladd(float8_e4m3_to_float32(a, fs),
                       float8_e4m3_to_float32(b, fs),
                       float8_e5m2_to_float32(d, fs), 0, fs), false, fs);
}

/* Cross-format: E5M2 inputs, E4M3 accumulator */
static uint8_t fmacc8_e5m2_to_e4m3(uint8_t a, uint8_t b, uint8_t d,
                                     float_status *fs)
{
    return float32_to_e4m3_with_nan(
        float32_muladd(float8_e5m2_to_float32(a, fs),
                       float8_e5m2_to_float32(b, fs),
                       float8_e4m3_to_float32(d, fs), 0, fs), fs);
}

/* Mixed-input: e4m3 × e5m2 → e4m3 */
static uint8_t fmacc8_e4m3xe5m2(uint8_t a, uint8_t b, uint8_t d,
                                 float_status *fs)
{
    return float32_to_e4m3_with_nan(
        float32_muladd(float8_e4m3_to_float32(a, fs),
                       float8_e5m2_to_float32(b, fs),
                       float8_e4m3_to_float32(d, fs), 0, fs), fs);
}

/* Mixed-input: e4m3 × e5m2 → e5m2 */
static uint8_t fmacc8_e4m3xe5m2_to_e5m2(uint8_t a, uint8_t b, uint8_t d,
                                          float_status *fs)
{
    return float32_to_float8_e5m2(
        float32_muladd(float8_e4m3_to_float32(a, fs),
                       float8_e5m2_to_float32(b, fs),
                       float8_e5m2_to_float32(d, fs), 0, fs), false, fs);
}

/* Mixed-input: e5m2 × e4m3 → e4m3 */
static uint8_t fmacc8_e5m2xe4m3(uint8_t a, uint8_t b, uint8_t d,
                                 float_status *fs)
{
    return float32_to_e4m3_with_nan(
        float32_muladd(float8_e5m2_to_float32(a, fs),
                       float8_e4m3_to_float32(b, fs),
                       float8_e4m3_to_float32(d, fs), 0, fs), fs);
}

/* Mixed-input: e5m2 × e4m3 → e5m2 */
static uint8_t fmacc8_e5m2xe4m3_to_e5m2(uint8_t a, uint8_t b, uint8_t d,
                                          float_status *fs)
{
    return float32_to_float8_e5m2(
        float32_muladd(float8_e5m2_to_float32(a, fs),
                       float8_e4m3_to_float32(b, fs),
                       float8_e5m2_to_float32(d, fs), 0, fs), false, fs);
}

/* Mixed-input: f16 × bf16 → f16 */
static uint16_t fmacc16_f16xbf16(uint16_t a, uint16_t b, uint16_t d,
                                  float_status *fs)
{
    return float32_to_float16(
        float32_muladd(float16_to_float32(a, true, fs),
                       bfloat16_to_float32(b, fs),
                       float16_to_float32(d, true, fs), 0, fs), true, fs);
}

/* Mixed-input: f16 × bf16 → bf16 */
static uint16_t fmacc16_f16xbf16_to_bf16(uint16_t a, uint16_t b, uint16_t d,
                                           float_status *fs)
{
    return float32_to_bfloat16(
        float32_muladd(float16_to_float32(a, true, fs),
                       bfloat16_to_float32(b, fs),
                       bfloat16_to_float32(d, fs), 0, fs), fs);
}

/* Mixed-input: bf16 × f16 → f16 */
static uint16_t fmacc16_bf16xf16(uint16_t a, uint16_t b, uint16_t d,
                                  float_status *fs)
{
    return float32_to_float16(
        float32_muladd(bfloat16_to_float32(a, fs),
                       float16_to_float32(b, true, fs),
                       float16_to_float32(d, true, fs), 0, fs), true, fs);
}

/* Mixed-input: bf16 × f16 → bf16 */
static uint16_t fmacc16_bf16xf16_to_bf16(uint16_t a, uint16_t b, uint16_t d,
                                           float_status *fs)
{
    return float32_to_bfloat16(
        float32_muladd(bfloat16_to_float32(a, fs),
                       float16_to_float32(b, true, fs),
                       bfloat16_to_float32(d, fs), 0, fs), fs);
}

static uint16_t fmacc16(uint16_t a, uint16_t b, uint16_t d, float_status *fs)
{
    return float16_muladd(a, b, d, 0, fs);
}

static uint16_t fmacc16_bfloat16(uint16_t a, uint16_t b, uint16_t d,
                                  float_status *fs)
{
    return bfloat16_muladd(a, b, d, 0, fs);
}

static uint32_t fmacc32(uint32_t a, uint32_t b, uint32_t d, float_status *fs)
{
    return float32_muladd(a, b, d, 0, fs);
}

static uint64_t fmacc64(uint64_t a, uint64_t b, uint64_t d, float_status *fs)
{
    return float64_muladd(a, b, d, 0, fs);
}

/* Vector Widening Floating-Point Fused Multiply-Add Instructions */
static uint16_t fwmacc8_e4m3(uint8_t a, uint8_t b, uint16_t d,
                              float_status *fs)
{
    return float16_muladd(float8_e4m3_to_float16(a, fs),
                          float8_e4m3_to_float16(b, fs), d, 0, fs);
}

static uint16_t fwmacc8_e5m2(uint8_t a, uint8_t b, uint16_t d,
                              float_status *fs)
{
    return float16_muladd(float8_e5m2_to_float16(a, fs),
                          float8_e5m2_to_float16(b, fs), d, 0, fs);
}

/* Widening FP8 -> BF16 accumulator */
static uint16_t fwmacc8_e4m3_bf16(uint8_t a, uint8_t b, uint16_t d,
                                   float_status *fs)
{
    return float32_to_bfloat16(
        float32_muladd(float8_e4m3_to_float32(a, fs),
                       float8_e4m3_to_float32(b, fs),
                       bfloat16_to_float32(d, fs), 0, fs), fs);
}

static uint16_t fwmacc8_e5m2_bf16(uint8_t a, uint8_t b, uint16_t d,
                                   float_status *fs)
{
    return float32_to_bfloat16(
        float32_muladd(float8_e5m2_to_float32(a, fs),
                       float8_e5m2_to_float32(b, fs),
                       bfloat16_to_float32(d, fs), 0, fs), fs);
}

/* Mixed-input: e4m3 × e5m2 → f16 */
static uint16_t fwmacc8_e4m3xe5m2(uint8_t a, uint8_t b, uint16_t d,
                                   float_status *fs)
{
    return float16_muladd(float8_e4m3_to_float16(a, fs),
                          float8_e5m2_to_float16(b, fs), d, 0, fs);
}

/* Mixed-input: e5m2 × e4m3 → f16 */
static uint16_t fwmacc8_e5m2xe4m3(uint8_t a, uint8_t b, uint16_t d,
                                   float_status *fs)
{
    return float16_muladd(float8_e5m2_to_float16(a, fs),
                          float8_e4m3_to_float16(b, fs), d, 0, fs);
}

/* Mixed-input: e4m3 × e5m2 → bf16 */
static uint16_t fwmacc8_e4m3xe5m2_bf16(uint8_t a, uint8_t b, uint16_t d,
                                        float_status *fs)
{
    return float32_to_bfloat16(
        float32_muladd(float8_e4m3_to_float32(a, fs),
                       float8_e5m2_to_float32(b, fs),
                       bfloat16_to_float32(d, fs), 0, fs), fs);
}

/* Mixed-input: e5m2 × e4m3 → bf16 */
static uint16_t fwmacc8_e5m2xe4m3_bf16(uint8_t a, uint8_t b, uint16_t d,
                                        float_status *fs)
{
    return float32_to_bfloat16(
        float32_muladd(float8_e5m2_to_float32(a, fs),
                       float8_e4m3_to_float32(b, fs),
                       bfloat16_to_float32(d, fs), 0, fs), fs);
}

static uint32_t fwmacc16(uint16_t a, uint16_t b, uint32_t d, float_status *fs)
{
    return float32_muladd(float16_to_float32(a, true, fs),
                          float16_to_float32(b, true, fs), d, 0, fs);
}

static uint32_t fwmacc16_bfloat16(uint16_t a, uint16_t b, uint32_t d,
                                   float_status *fs)
{
    return float32_muladd(bfloat16_to_float32(a, fs),
                          bfloat16_to_float32(b, fs), d, 0, fs);
}

/* Mixed-input: f16 × bf16 → f32 */
static uint32_t fwmacc16_f16xbf16(uint16_t a, uint16_t b, uint32_t d,
                                   float_status *fs)
{
    return float32_muladd(float16_to_float32(a, true, fs),
                          bfloat16_to_float32(b, fs), d, 0, fs);
}

/* Mixed-input: bf16 × f16 → f32 */
static uint32_t fwmacc16_bf16xf16(uint16_t a, uint16_t b, uint32_t d,
                                   float_status *fs)
{
    return float32_muladd(bfloat16_to_float32(a, fs),
                          float16_to_float32(b, true, fs), d, 0, fs);
}

static uint64_t fwmacc32(uint32_t a, uint32_t b, uint64_t d, float_status *fs)
{
    return float64_muladd(float32_to_float64(a, fs),
                          float32_to_float64(b, fs), d, 0, fs);
}

static uint32_t fqwmacc8_e4m3(uint8_t a, uint8_t b, uint32_t d,
                               float_status *fs)
{
    return float32_muladd(float8_e4m3_to_float32(a, fs),
                          float8_e4m3_to_float32(b, fs), d, 0, fs);
}

static uint32_t fqwmacc8_e5m2(uint8_t a, uint8_t b, uint32_t d,
                               float_status *fs)
{
    return float32_muladd(float8_e5m2_to_float32(a, fs),
                          float8_e5m2_to_float32(b, fs), d, 0, fs);
}

/* Mixed-input: e4m3 × e5m2 → f32 */
static uint32_t fqwmacc8_e4m3xe5m2(uint8_t a, uint8_t b, uint32_t d,
                                    float_status *fs)
{
    return float32_muladd(float8_e4m3_to_float32(a, fs),
                          float8_e5m2_to_float32(b, fs), d, 0, fs);
}

/* Mixed-input: e5m2 × e4m3 → f32 */
static uint32_t fqwmacc8_e5m2xe4m3(uint8_t a, uint8_t b, uint32_t d,
                                    float_status *fs)
{
    return float32_muladd(float8_e5m2_to_float32(a, fs),
                          float8_e4m3_to_float32(b, fs), d, 0, fs);
}

static uint64_t fqwmacc16(uint16_t a, uint16_t b, uint64_t d, float_status *fs)
{
    return float64_muladd(float16_to_float64(a, true, fs),
                          float16_to_float64(b, true, fs), d, 0, fs);
}

static uint64_t fqwmacc16bf(uint16_t a, uint16_t b, uint64_t d,
                             float_status *fs)
{
    return float64_muladd(bfloat16_to_float64(a, fs),
                          bfloat16_to_float64(b, fs), d, 0, fs);
}

/* Mixed-input: f16 × bf16 → f64 */
static uint64_t fqwmacc16_f16xbf16(uint16_t a, uint16_t b, uint64_t d,
                                    float_status *fs)
{
    return float64_muladd(float16_to_float64(a, true, fs),
                          bfloat16_to_float64(b, fs), d, 0, fs);
}

/* Mixed-input: bf16 × f16 → f64 */
static uint64_t fqwmacc16_bf16xf16(uint16_t a, uint16_t b, uint64_t d,
                                    float_status *fs)
{
    return float64_muladd(bfloat16_to_float64(a, fs),
                          float16_to_float64(b, true, fs), d, 0, fs);
}

RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3, OP_UUU_B, fmacc8_e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2, OP_UUU_B, fmacc8_e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2_from_e4m3, OP_UUU_B,
        fmacc8_e4m3_to_e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3_from_e5m2, OP_UUU_B,
        fmacc8_e5m2_to_e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f16,  OP_UUU_H, fmacc16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_bf16, OP_UUU_H, fmacc16_bfloat16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f32,  OP_UUU_W, fmacc32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f64,  OP_UUU_D, fmacc64);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3_e4m3_e5m2, OP_UUU_B,
        fmacc8_e4m3xe5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2_e4m3_e5m2, OP_UUU_B,
        fmacc8_e4m3xe5m2_to_e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3_e5m2_e4m3, OP_UUU_B,
        fmacc8_e5m2xe4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2_e5m2_e4m3, OP_UUU_B,
        fmacc8_e5m2xe4m3_to_e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f16_f16_bf16, OP_UUU_H,
        fmacc16_f16xbf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_bf16_f16_bf16, OP_UUU_H,
        fmacc16_f16xbf16_to_bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f16_bf16_f16, OP_UUU_H,
        fmacc16_bf16xf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_bf16_bf16_f16, OP_UUU_H,
        fmacc16_bf16xf16_to_bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e4m3, WOP_UUU_B, fwmacc8_e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e5m2, WOP_UUU_B, fwmacc8_e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e4m3, WOP_UUU_B,
        fwmacc8_e4m3_bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e5m2, WOP_UUU_B,
        fwmacc8_e5m2_bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_f16, WOP_UUU_H, fwmacc16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_bf16, WOP_UUU_H,
        fwmacc16_bfloat16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f64_f32, WOP_UUU_W, fwmacc32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e4m3_e5m2, WOP_UUU_B,
        fwmacc8_e4m3xe5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e5m2_e4m3, WOP_UUU_B,
        fwmacc8_e5m2xe4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e4m3_e5m2, WOP_UUU_B,
        fwmacc8_e4m3xe5m2_bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e5m2_e4m3, WOP_UUU_B,
        fwmacc8_e5m2xe4m3_bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_f16_bf16, WOP_UUU_H,
        fwmacc16_f16xbf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_bf16_f16, WOP_UUU_H,
        fwmacc16_bf16xf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e4m3, QWOP_UUU_B,
        fqwmacc8_e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e5m2, QWOP_UUU_B,
        fqwmacc8_e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_f16, QWOP_UUU_H, fqwmacc16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_bf16, QWOP_UUU_H,
        fqwmacc16bf);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e4m3_e5m2, QWOP_UUU_B,
        fqwmacc8_e4m3xe5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e5m2_e4m3, QWOP_UUU_B,
        fqwmacc8_e5m2xe4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_f16_bf16, QWOP_UUU_H,
        fqwmacc16_f16xbf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_bf16_f16, QWOP_UUU_H,
        fqwmacc16_bf16xf16);

/* Widening FP4 E2M1 -> FP8 E4M3 */
static uint8_t fwmacc4_e2m1(uint32_t a_raw, uint32_t b_raw, uint8_t d,
                             float_status *fs)
{
    return float8_e4m3_muladd(
        float4_e2m1_to_float8_e4m3(make_float4_e2m1(a_raw), fs),
        float4_e2m1_to_float8_e4m3(make_float4_e2m1(b_raw), fs),
        d, 0, fs);
}

/* Widening FP4 E2M1 -> FP8 E5M2 */
static uint8_t fwmacc4_e2m1_e5m2(uint32_t a_raw, uint32_t b_raw, uint8_t d,
                                  float_status *fs)
{
    return float8_e5m2_muladd(
        float4_e2m1_to_float8_e5m2(make_float4_e2m1(a_raw), fs),
        float4_e2m1_to_float8_e5m2(make_float4_e2m1(b_raw), fs),
        d, 0, fs);
}

/* Quad-widening FP4 E2M1 -> FP16 */
static uint16_t fqwmacc4_e2m1(uint32_t a_raw, uint32_t b_raw, uint16_t d,
                               float_status *fs)
{
    return float16_muladd(
        float4_e2m1_to_float16(make_float4_e2m1(a_raw), fs),
        float4_e2m1_to_float16(make_float4_e2m1(b_raw), fs),
        d, 0, fs);
}

/* Quad-widening FP4 E2M1 -> BF16 */
static uint16_t fqwmacc4_e2m1_bf16(uint32_t a_raw, uint32_t b_raw, uint16_t d,
                                    float_status *fs)
{
    return bfloat16_muladd(
        float4_e2m1_to_bfloat16(make_float4_e2m1(a_raw), fs),
        float4_e2m1_to_bfloat16(make_float4_e2m1(b_raw), fs),
        d, 0, fs);
}

/* Octet-widening (W=8) FP4 E2M1 → FP32 */
static uint32_t fo8wmacc4_e2m1(uint32_t a_raw, uint32_t b_raw, uint32_t d,
                                float_status *fs)
{
    /* E2M1→float16→float32, multiply in float32, accumulate */
    float32 fa = float16_to_float32(
                     float4_e2m1_to_float16(make_float4_e2m1(a_raw), fs),
                     true, fs);
    float32 fb = float16_to_float32(
                     float4_e2m1_to_float16(make_float4_e2m1(b_raw), fs),
                     true, fs);
    return float32_muladd(fa, fb, d, 0, fs);
}

/* Octet-widening (W=8) FP8 E4M3 → FP64 */
static uint64_t fo8wmacc8_e4m3(uint8_t a, uint8_t b, uint64_t d,
                                float_status *fs)
{
    return float64_muladd(float8_e4m3_to_float64(a, fs),
                          float8_e4m3_to_float64(b, fs), d, 0, fs);
}

/* Octet-widening (W=8) FP8 E5M2 → FP64 */
static uint64_t fo8wmacc8_e5m2(uint8_t a, uint8_t b, uint64_t d,
                                float_status *fs)
{
    return float64_muladd(float8_e5m2_to_float64(a, fs),
                          float8_e5m2_to_float64(b, fs), d, 0, fs);
}

/* Octet-widening mixed E4M3 × E5M2 → FP64 */
static uint64_t fo8wmacc8_e4m3xe5m2(uint8_t a, uint8_t b, uint64_t d,
                                     float_status *fs)
{
    return float64_muladd(float8_e4m3_to_float64(a, fs),
                          float8_e5m2_to_float64(b, fs), d, 0, fs);
}

/* Octet-widening mixed E5M2 × E4M3 → FP64 */
static uint64_t fo8wmacc8_e5m2xe4m3(uint8_t a, uint8_t b, uint64_t d,
                                     float_status *fs)
{
    return float64_muladd(float8_e5m2_to_float64(a, fs),
                          float8_e4m3_to_float64(b, fs), d, 0, fs);
}

/* FP4 widening: 4-bit FP -> 8-bit FP accumulate */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfwmmacc_vv_e4m3_e2m1, uint8_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, fwmacc4_e2m1)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfwmmacc_vv_e5m2_e2m1, uint8_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4,
        fwmacc4_e2m1_e5m2)

/* FP4 quad-widening: 4-bit FP -> 16-bit FP accumulate */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfqmmacc_vv_f16_e2m1, uint16_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, fqwmacc4_e2m1)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfqmmacc_vv_bf16_e2m1, uint16_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4,
        fqwmacc4_e2m1_bf16)

/* Octet-widening (W=8) FP4 E2M1 → FP32 */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vf8wmmacc_vv_f32_e2m1, uint32_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4,
        fo8wmacc4_e2m1)

/* Octet-widening (W=8) FP8 → FP64 */
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e4m3, O8WOP_UUU_D,
        fo8wmacc8_e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e5m2, O8WOP_UUU_D,
        fo8wmacc8_e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e4m3_e5m2, O8WOP_UUU_D,
        fo8wmacc8_e4m3xe5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e5m2_e4m3, O8WOP_UUU_D,
        fo8wmacc8_e5m2xe4m3)

/* ── Microscaling (MX) variants: vm=0, scale from v0 ────────────────────── */

/* vfmmacc MX same-width */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_mx, uint8_t, uint8_t,
        mx_e4m3_to_f64, mx_e4m3_to_f64, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_mx, uint8_t, uint8_t,
        mx_e5m2_to_f64, mx_e5m2_to_f64, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_from_e4m3_mx, uint8_t, uint8_t,
        mx_e4m3_to_f64, mx_e4m3_to_f64, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_from_e5m2_mx, uint8_t, uint8_t,
        mx_e5m2_to_f64, mx_e5m2_to_f64, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_e4m3_e5m2_mx, uint8_t, uint8_t,
        mx_e4m3_to_f64, mx_e5m2_to_f64, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_e4m3_e5m2_mx, uint8_t, uint8_t,
        mx_e4m3_to_f64, mx_e5m2_to_f64, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_e5m2_e4m3_mx, uint8_t, uint8_t,
        mx_e5m2_to_f64, mx_e4m3_to_f64, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_e5m2_e4m3_mx, uint8_t, uint8_t,
        mx_e5m2_to_f64, mx_e4m3_to_f64, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_mx, uint16_t, uint16_t,
        mx_f16_to_f64, mx_f16_to_f64, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_mx, uint16_t, uint16_t,
        mx_bf16_to_f64, mx_bf16_to_f64, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_f16_bf16_mx, uint16_t, uint16_t,
        mx_f16_to_f64, mx_bf16_to_f64, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_f16_bf16_mx, uint16_t,
        uint16_t, mx_f16_to_f64, mx_bf16_to_f64, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_bf16_f16_mx, uint16_t, uint16_t,
        mx_bf16_to_f64, mx_f16_to_f64, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_bf16_f16_mx, uint16_t,
        uint16_t, mx_bf16_to_f64, mx_f16_to_f64, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f32_mx, uint32_t, uint32_t,
        mx_f32_to_f64, mx_f32_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f64_mx, uint64_t, uint64_t,
        mx_f64_to_f64, mx_f64_to_f64, f64)

/* vfwmmacc MX widening (byte-aligned inputs) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e4m3_mx, uint16_t, uint8_t,
        mx_e4m3_to_f64, mx_e4m3_to_f64, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e4m3_mx, uint16_t, uint8_t,
        mx_e4m3_to_f64, mx_e4m3_to_f64, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e5m2_mx, uint16_t, uint8_t,
        mx_e5m2_to_f64, mx_e5m2_to_f64, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e5m2_mx, uint16_t, uint8_t,
        mx_e5m2_to_f64, mx_e5m2_to_f64, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e4m3_e5m2_mx, uint16_t,
        uint8_t, mx_e4m3_to_f64, mx_e5m2_to_f64, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e4m3_e5m2_mx, uint16_t,
        uint8_t, mx_e4m3_to_f64, mx_e5m2_to_f64, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e5m2_e4m3_mx, uint16_t,
        uint8_t, mx_e5m2_to_f64, mx_e4m3_to_f64, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e5m2_e4m3_mx, uint16_t,
        uint8_t, mx_e5m2_to_f64, mx_e4m3_to_f64, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_f16_mx, uint32_t, uint16_t,
        mx_f16_to_f64, mx_f16_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_bf16_mx, uint32_t, uint16_t,
        mx_bf16_to_f64, mx_bf16_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_f16_bf16_mx, uint32_t,
        uint16_t, mx_f16_to_f64, mx_bf16_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_bf16_f16_mx, uint32_t,
        uint16_t, mx_bf16_to_f64, mx_f16_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f64_f32_mx, uint64_t, uint32_t,
        mx_f32_to_f64, mx_f32_to_f64, f64)

/* vfwmmacc MX 4-bit inputs (E2M1 only) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfwmmacc_vv_e4m3_e2m1_mx, uint8_t,
        tile_extract_uint4, tile_extract_uint4, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfwmmacc_vv_e5m2_e2m1_mx, uint8_t,
        tile_extract_uint4, tile_extract_uint4, e5m2)

/* vfqmmacc MX quad-widening (byte-aligned inputs) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e4m3_mx, uint32_t, uint8_t,
        mx_e4m3_to_f64, mx_e4m3_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e5m2_mx, uint32_t, uint8_t,
        mx_e5m2_to_f64, mx_e5m2_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e4m3_e5m2_mx, uint32_t,
        uint8_t, mx_e4m3_to_f64, mx_e5m2_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e5m2_e4m3_mx, uint32_t,
        uint8_t, mx_e5m2_to_f64, mx_e4m3_to_f64, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_f16_mx, uint64_t, uint16_t,
        mx_f16_to_f64, mx_f16_to_f64, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_bf16_mx, uint64_t, uint16_t,
        mx_bf16_to_f64, mx_bf16_to_f64, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_f16_bf16_mx, uint64_t,
        uint16_t, mx_f16_to_f64, mx_bf16_to_f64, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_bf16_f16_mx, uint64_t,
        uint16_t, mx_bf16_to_f64, mx_f16_to_f64, f64)

/* vfqmmacc MX 4-bit inputs (E2M1 only) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfqmmacc_vv_f16_e2m1_mx, uint16_t,
        tile_extract_uint4, tile_extract_uint4, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfqmmacc_vv_bf16_e2m1_mx, uint16_t,
        tile_extract_uint4, tile_extract_uint4, bf16)

/* vf8wmmacc MX: E2M1+scale→FP32 (SEW=32, W=8, vm=0) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vf8wmmacc_vv_f32_e2m1_mx, uint32_t,
        tile_extract_uint4, tile_extract_uint4, f32)

/* vf8wmmacc MX: OFP8+scale→FP64 (SEW=64, W=8, vm=0) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e4m3_mx, uint64_t, uint8_t,
        mx_e4m3_to_f64, mx_e4m3_to_f64, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e5m2_mx, uint64_t, uint8_t,
        mx_e5m2_to_f64, mx_e5m2_to_f64, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e4m3_e5m2_mx, uint64_t,
        uint8_t, mx_e4m3_to_f64, mx_e5m2_to_f64, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e5m2_e4m3_mx, uint64_t,
        uint8_t, mx_e5m2_to_f64, mx_e4m3_to_f64, f64)

/* vfwimmacc: signed integer (byte-aligned) inputs → FP accumulator, E8M0 MX */
/* I8 → F16/BF16 (sew=1, widening=2) */
GEN_ZVVMM_VFIMMACC_VV(vfwimmacc_vv_f16_ss,  uint16_t, int8_t,  int8_t,  int64_t,
    f16)
GEN_ZVVMM_VFIMMACC_VV(vfwimmacc_vv_bf16_ss, uint16_t, int8_t,  int8_t,  int64_t,
    bf16)
/* I16 → F32 (sew=2, widening=2) */
GEN_ZVVMM_VFIMMACC_VV(vfwimmacc_vv_f32_ss,  uint32_t, int16_t, int16_t, int64_t,
    f32)

/* vfqimmacc: signed integer inputs → FP accumulator, E8M0 MX */
/* I4 nibble → F16/BF16 (sew=1, widening=4) */
GEN_ZVVMM_VFIMMACC_VV_4BIT(vfqimmacc_vv_f16_ss,  uint16_t, int32_t,
    tile_extract_int4, tile_extract_int4, f16)
GEN_ZVVMM_VFIMMACC_VV_4BIT(vfqimmacc_vv_bf16_ss, uint16_t, int32_t,
    tile_extract_int4, tile_extract_int4, bf16)
/* I8 → F32 (sew=2, widening=4) */
GEN_ZVVMM_VFIMMACC_VV(vfqimmacc_vv_f32_ss,  uint32_t, int8_t,  int8_t,  int64_t,
    f32)
/* I16 → F64 (sew=3, widening=4) */
GEN_ZVVMM_VFIMMACC_VV(vfqimmacc_vv_f64_ss,  uint64_t, int16_t, int16_t, int64_t,
    f64)

/* vf8wimmacc: signed integer inputs → FP accumulator, E8M0 MX (W=8) */
/* I4 nibble → F32 (sew=2, widening=8) */
GEN_ZVVMM_VFIMMACC_VV_4BIT(vf8wimmacc_vv_f32_ss, uint32_t, int32_t,
    tile_extract_int4, tile_extract_int4, f32)
/* I8 → F64 (sew=3, widening=8) */
GEN_ZVVMM_VFIMMACC_VV(vf8wimmacc_vv_f64_ss, uint64_t, int8_t, int8_t, int64_t,
    f64)

typedef void gen_helper_vmmacc(TCGv_ptr, TCGv_ptr, TCGv_ptr, TCGv_ptr,
                               TCGv_env, TCGv_i32);

/*
 * Compute log2(mul_c) for the accumulator tile register group, for the
 * lambda encoded as vlambda (as in vtype.lambda[2:0]).
 * mul_c = vlenb / (sewb * lambda^2).  Returns -1 if the configuration
 * is illegal (vlambda == 0 or mul_c not in {1, 2, 4, 8, 16}).
 */
static int8_t zvvmm_mul_c_log2(DisasContext *s, uint32_t vlambda)
{
    if (vlambda == 0) {
        return -1;
    }

    uint32_t lambda_log2 = vlambda - 1;
    uint32_t vlenb_log2 = ctz32(s->cfg_ptr->vlenb);
    int32_t mul_c_log2 = vlenb_log2 - s->sew - 2 * lambda_log2;

    if (mul_c_log2 < 0 || mul_c_log2 > 4) {
        return -1;
    }
    return (int8_t)mul_c_log2;
}

static bool zvvmm_ext_check(DisasContext *s, uint32_t ext_offset)
{
    if (ext_offset == 0) {
        return false;
    }
    return *(const bool *)((const char *)s->cfg_ptr + ext_offset);
}

/*
 * Operand rules shared by every Zvvmm multiply-accumulate:
 * - vstart must be zero.
 * - The C group (vd, 2^mul_c_log2 registers) must not overlap the A group
 *   (vs1) or the B group (vs2), whatever the value of VL.
 * - With vm=0 (microscaling), v0 holds the scales, so none of vd, vs1 and
 *   vs2 may overlap v0.
 */
static bool zvvmm_macc_operands_ok(DisasContext *s, arg_rmrr *a,
                                   int8_t mul_c_log2)
{
    int8_t c_regs = 1 << mul_c_log2;
    int8_t ab_regs = 1 << s->lmul;

    if (!s->vstart_eq_zero) {
        return false;
    }
    if (is_overlapped(a->rd, c_regs, a->rs1, ab_regs) ||
        is_overlapped(a->rd, c_regs, a->rs2, ab_regs)) {
        return false;
    }
    if (a->vm == 0 &&
        (is_overlapped(a->rd, c_regs, 0, 1) ||
         is_overlapped(a->rs1, ab_regs, 0, 1) ||
         is_overlapped(a->rs2, ab_regs, 0, 1))) {
        return false;
    }
    return true;
}

/*
 * The helpers check VL at run time and raise illegal-instruction, so save
 * the opcode for xtval. gen_set_rm() may already have saved it.
 */
static bool zvvmm_macc_gen(DisasContext *s, arg_rmrr *a, uint32_t vm,
                           gen_helper_vmmacc *fn)
{
    if (!s->insn_start_updated) {
        decode_save_opc(s, 0);
    }
    return opivv_trans(a->rd, a->rs1, a->rs2, vm, fn, s);
}

/*
 * Integer MACC dispatch tables: fns[altfmt_a][altfmt_b][sew]
 *
 * Helper selection is performed at translation time based on altfmt_a,
 * altfmt_b, and sew, which are all captured in the TB flags.  This is
 * correct because vsetvl (which sets these fields in vtype) is a context-
 * synchronising instruction that ends the current TB.  Any change to
 * altfmt_a, altfmt_b, or sew therefore triggers TB lookup/recompilation
 * with the new flag values, guaranteeing that the dispatch table index
 * always matches the current vtype configuration.
 */
static bool zvvmm_macc_trans(DisasContext *s, arg_rmrr *a,
                             gen_helper_vmmacc * const fns[2][2][4],
                             gen_helper_vmmacc * const mxint_fns[2][4],
                             const uint32_t ext_offsets[4],
                             int widening)
{
    if (!zvvmm_ext_check(s, ext_offsets[s->sew])) {
        return false;
    }

    int8_t mul_c_log2 = zvvmm_mul_c_log2(s, s->vlambda);

    if (mul_c_log2 >= 0 && s->lmul >= 0 && vext_check_isa_ill(s) &&
        require_align(a->rd, mul_c_log2) &&
        require_align(a->rs1, s->lmul) && require_align(a->rs2, s->lmul) &&
        zvvmm_macc_operands_ok(s, a, mul_c_log2)) {

        if (a->vm == 0) {
            /* MXINT path: signed integer inputs, FP accumulator, E8M0 microscaled.
             * OCP MX defines MXINT as signed-only; altfmt_a/altfmt_b must be 0.
             * FP accumulator needs the dynamic rounding mode. */
            gen_set_rm(s, RISCV_FRM_DYN);
            if (!mxint_fns || !s->cfg_ptr->ext_zvvfmmmx) {
                return false;
            }
            if (s->altfmt_a || s->altfmt_b) {
                return false;
            }
            /* MX legality: EEW_C × λ ≥ pw (pw=16 bits for E8M0 paired) */
            if (((8u << s->sew) << (s->vlambda - 1)) < 16) {
                return false;
            }
            if (s->bs && widening * (1 << s->lmul) > (8u << s->sew)) {
                return false;
            }
            gen_helper_vmmacc *mxint_fn = mxint_fns[s->altfmt][s->sew];
            if (mxint_fn) {
                return zvvmm_macc_gen(s, a, 0, mxint_fn);
            }
            return false;
        }

        /* vm=1: integer MACC */
        gen_helper_vmmacc *fn = fns[s->altfmt_a][s->altfmt_b][s->sew];
        if (fn) {
            return zvvmm_macc_gen(s, a, a->vm, fn);
        }
    }

    return false;
}

/*
 * FP MACC dispatch tables: fns[altfmt_a][altfmt_b][altfmt][sew]
 *
 * For FP MACC instructions, altfmt_a and altfmt_b select the input FP
 * formats (which may differ for mixed-input operations), while altfmt
 * independently selects the output/accumulator format.
 */
static bool zvvmm_fmacc_trans(DisasContext *s, arg_rmrr *a,
                              gen_helper_vmmacc * const fns[2][2][2][4],
                              gen_helper_vmmacc * const mx_fns[2][2][2][4],
                              const uint32_t ext_offsets[2][2][4],
                              int widening)
{
    if (!zvvmm_ext_check(s, ext_offsets[s->altfmt_a][s->altfmt][s->sew])) {
        return false;
    }
    if (!zvvmm_ext_check(s, ext_offsets[s->altfmt_b][s->altfmt][s->sew])) {
        return false;
    }

    int8_t mul_c_log2 = zvvmm_mul_c_log2(s, s->vlambda);

    if (mul_c_log2 >= 0 && s->lmul >= 0 && vext_check_isa_ill(s) &&
        require_align(a->rd, mul_c_log2) &&
        require_align(a->rs1, s->lmul) && require_align(a->rs2, s->lmul) &&
        zvvmm_macc_operands_ok(s, a, mul_c_log2)) {

        /* All FP MACC paths use the dynamic rounding mode from frm */
        gen_set_rm(s, RISCV_FRM_DYN);

        if (a->vm == 0) {
            /* Microscaling (MX) path: vm=0 with E8M0 scale from v0 */
            if (!s->cfg_ptr->ext_zvvfmmmx) {
                return false;
            }
            /* MX legality: EEW_C × λ ≥ pw (pw=16 bits for E8M0 paired) */
            if (((8u << s->sew) << (s->vlambda - 1)) < 16) {
                return false;
            }
            /* BS=16 legality: widening × LMUL ≤ SEW, with SEW in bits */
            if (s->bs && widening * (1 << s->lmul) > (8u << s->sew)) {
                return false;
            }
            gen_helper_vmmacc *mx_fn =
                mx_fns[s->altfmt_a][s->altfmt_b][s->altfmt][s->sew];
            if (mx_fn) {
                return zvvmm_macc_gen(s, a, 0, mx_fn);
            }
            return false;
        }

        /* vm=1: unmasked non-MX path */
        gen_helper_vmmacc *fn = fns[s->altfmt_a][s->altfmt_b][s->altfmt][s->sew];
        if (fn) {
            return zvvmm_macc_gen(s, a, 1, fn);
        }
    }

    return false;
}

static bool trans_vmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0: signed x signed */
            { gen_helper_vmmacc_vv_b,
              gen_helper_vmmacc_vv_h,
              gen_helper_vmmacc_vv_w,
              gen_helper_vmmacc_vv_d },
            /* altfmt_b = 1: signed x unsigned */
            { gen_helper_vmmacc_vv_b_su,
              gen_helper_vmmacc_vv_h_su,
              gen_helper_vmmacc_vv_w_su,
              gen_helper_vmmacc_vv_d_su }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0: unsigned x signed */
            { gen_helper_vmmacc_vv_b_us,
              gen_helper_vmmacc_vv_h_us,
              gen_helper_vmmacc_vv_w_us,
              gen_helper_vmmacc_vv_d_us },
            /* altfmt_b = 1: unsigned x unsigned */
            { gen_helper_vmmacc_vv_b_u,
              gen_helper_vmmacc_vv_h_u,
              gen_helper_vmmacc_vv_w_u,
              gen_helper_vmmacc_vv_d_u }
        }
    };
    static const uint32_t ext_offsets[4] = {
        CPU_CFG_OFFSET(ext_zvvmmb), CPU_CFG_OFFSET(ext_zvvmmh),
        CPU_CFG_OFFSET(ext_zvvmmw), CPU_CFG_OFFSET(ext_zvvmmd)
    };
    /* vm=0 is reserved for same-width integer MACC */
    return zvvmm_macc_trans(s, a, fns, NULL, ext_offsets, 1);
}

static bool trans_vwmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0: signed x signed */
            { gen_helper_vwmmacc_vv_b,
              gen_helper_vwmmacc_vv_h,
              gen_helper_vwmmacc_vv_w,
              gen_helper_vwmmacc_vv_d },
            /* altfmt_b = 1: signed x unsigned */
            { gen_helper_vwmmacc_vv_b_su,
              gen_helper_vwmmacc_vv_h_su,
              gen_helper_vwmmacc_vv_w_su,
              gen_helper_vwmmacc_vv_d_su }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0: unsigned x signed */
            { gen_helper_vwmmacc_vv_b_us,
              gen_helper_vwmmacc_vv_h_us,
              gen_helper_vwmmacc_vv_w_us,
              gen_helper_vwmmacc_vv_d_us },
            /* altfmt_b = 1: unsigned x unsigned */
            { gen_helper_vwmmacc_vv_b_u,
              gen_helper_vwmmacc_vv_h_u,
              gen_helper_vwmmacc_vv_w_u,
              gen_helper_vwmmacc_vv_d_u }
        }
    };
    static const uint32_t ext_offsets[4] = {
        CPU_CFG_OFFSET(ext_zvvmmi4b), CPU_CFG_OFFSET(ext_zvvmmbh),
        CPU_CFG_OFFSET(ext_zvvmmhw),  CPU_CFG_OFFSET(ext_zvvmmwd)
    };
    /* vm=0: vfwimmacc — signed integer inputs, FP accumulator, E8M0 microscaled */
    static gen_helper_vmmacc * const mxint_fns[2][4] = {
        /* altfmt = 0 (F16/F32) */
        { NULL, gen_helper_vfwimmacc_vv_f16_ss,
          gen_helper_vfwimmacc_vv_f32_ss, NULL },
        /* altfmt = 1 (BF16) */
        { NULL, gen_helper_vfwimmacc_vv_bf16_ss, NULL, NULL }
    };
    return zvvmm_macc_trans(s, a, fns, mxint_fns, ext_offsets, 2);
}

static bool trans_vqmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0: signed x signed */
            { NULL,
              gen_helper_vqmmacc_vv_h,
              gen_helper_vqmmacc_vv_w,
              gen_helper_vqmmacc_vv_d },
            /* altfmt_b = 1: signed x unsigned */
            { NULL,
              gen_helper_vqmmacc_vv_h_su,
              gen_helper_vqmmacc_vv_w_su,
              gen_helper_vqmmacc_vv_d_su }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0: unsigned x signed */
            { NULL,
              gen_helper_vqmmacc_vv_h_us,
              gen_helper_vqmmacc_vv_w_us,
              gen_helper_vqmmacc_vv_d_us },
            /* altfmt_b = 1: unsigned x unsigned */
            { NULL,
              gen_helper_vqmmacc_vv_h_u,
              gen_helper_vqmmacc_vv_w_u,
              gen_helper_vqmmacc_vv_d_u }
        }
    };
    static const uint32_t ext_offsets[4] = {
        0,                            CPU_CFG_OFFSET(ext_zvvmmi4h),
        CPU_CFG_OFFSET(ext_zvvmmbw),  CPU_CFG_OFFSET(ext_zvvmmhd)
    };
    /* vm=0: vfqimmacc — signed integer inputs, FP accumulator, E8M0 microscaled */
    static gen_helper_vmmacc * const mxint_fns[2][4] = {
        /* altfmt = 0 (F16/F32/F64) */
        { NULL, gen_helper_vfqimmacc_vv_f16_ss,
          gen_helper_vfqimmacc_vv_f32_ss,
          gen_helper_vfqimmacc_vv_f64_ss },
        /* altfmt = 1 (BF16) */
        { NULL, gen_helper_vfqimmacc_vv_bf16_ss, NULL, NULL }
    };
    return zvvmm_macc_trans(s, a, fns, mxint_fns, ext_offsets, 4);
}

static bool trans_v8wmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0: signed x signed */
            { NULL, NULL,
              gen_helper_v8wmmacc_vv_w,
              gen_helper_v8wmmacc_vv_d },
            /* altfmt_b = 1: signed x unsigned */
            { NULL, NULL,
              gen_helper_v8wmmacc_vv_w_su,
              gen_helper_v8wmmacc_vv_d_su }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0: unsigned x signed */
            { NULL, NULL,
              gen_helper_v8wmmacc_vv_w_us,
              gen_helper_v8wmmacc_vv_d_us },
            /* altfmt_b = 1: unsigned x unsigned */
            { NULL, NULL,
              gen_helper_v8wmmacc_vv_w_u,
              gen_helper_v8wmmacc_vv_d_u }
        }
    };
    static const uint32_t ext_offsets[4] = {
        0, 0,
        CPU_CFG_OFFSET(ext_zvvmmi4w), CPU_CFG_OFFSET(ext_zvvmmbd)
    };
    /* vm=0: vf8wimmacc — signed integer inputs, FP accumulator, E8M0 MX */
    static gen_helper_vmmacc * const mxint_fns[2][4] = {
        /* altfmt = 0 (FP32/FP64) */
        { NULL, NULL,
          gen_helper_vf8wimmacc_vv_f32_ss,
          gen_helper_vf8wimmacc_vv_f64_ss },
        /* altfmt = 1 */
        { NULL, NULL, NULL, NULL }
    };
    return zvvmm_macc_trans(s, a, fns, mxint_fns, ext_offsets, 8);
}

static bool trans_vfmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 (same: e4m3/f16/f32/f64) */
            {
                { gen_helper_vfmmacc_vv_e4m3, gen_helper_vfmmacc_vv_f16,
                  gen_helper_vfmmacc_vv_f32,  gen_helper_vfmmacc_vv_f64 },
                { gen_helper_vfmmacc_vv_e5m2_from_e4m3, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 (mixed: A=e4m3/f16, B=e5m2/bf16) */
            {
                { gen_helper_vfmmacc_vv_e4m3_e4m3_e5m2,
                  gen_helper_vfmmacc_vv_f16_f16_bf16, NULL, NULL },
                { gen_helper_vfmmacc_vv_e5m2_e4m3_e5m2,
                  gen_helper_vfmmacc_vv_bf16_f16_bf16, NULL, NULL }
            }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0 (mixed: A=e5m2/bf16, B=e4m3/f16) */
            {
                { gen_helper_vfmmacc_vv_e4m3_e5m2_e4m3,
                  gen_helper_vfmmacc_vv_f16_bf16_f16, NULL, NULL },
                { gen_helper_vfmmacc_vv_e5m2_e5m2_e4m3,
                  gen_helper_vfmmacc_vv_bf16_bf16_f16, NULL, NULL }
            },
            /* altfmt_b = 1 (same: e5m2/bf16) */
            {
                { gen_helper_vfmmacc_vv_e4m3_from_e5m2, NULL, NULL, NULL },
                { gen_helper_vfmmacc_vv_e5m2, gen_helper_vfmmacc_vv_bf16,
                  NULL, NULL }
            }
        }
    };
    static const uint32_t ext_offsets[2][2][4] = {
        { { CPU_CFG_OFFSET(ext_zvvfmmofp8), CPU_CFG_OFFSET(ext_zvvfmmh),
            CPU_CFG_OFFSET(ext_zvvfmmf),    CPU_CFG_OFFSET(ext_zvvfmmd) },
          { CPU_CFG_OFFSET(ext_zvvfmmofp8), CPU_CFG_OFFSET(ext_zvvfmmh),
            0, 0 } },
        { { CPU_CFG_OFFSET(ext_zvvfmmofp8), CPU_CFG_OFFSET(ext_zvvfmmbf16),
            0, 0 },
          { CPU_CFG_OFFSET(ext_zvvfmmofp8), CPU_CFG_OFFSET(ext_zvvfmmbf16),
            0, 0 } }
    };
    /*
     * Spec commit 0e150889 (2026-06-18) removed Zvvxofp8mm / Zvvxnofp8mm
     * (W=1 OFP8-MX -> OFP8) from the extension table.  The non-widening
     * OFP8 -> OFP8 MX path is therefore reserved; all sew=0 (OFP8 accum)
     * slots below must remain NULL.  The unscaled OFP8 path (vm=1) is
     * unaffected and stays in the `fns` table above under Zvvofp8mm.
     */
    static gen_helper_vmmacc * const mx_fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 */
            {
                { NULL, gen_helper_vfmmacc_vv_f16_mx,
                  gen_helper_vfmmacc_vv_f32_mx,  gen_helper_vfmmacc_vv_f64_mx },
                { NULL, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 */
            {
                { NULL, gen_helper_vfmmacc_vv_f16_f16_bf16_mx, NULL, NULL },
                { NULL, gen_helper_vfmmacc_vv_bf16_f16_bf16_mx, NULL, NULL }
            }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0 */
            {
                { NULL, gen_helper_vfmmacc_vv_f16_bf16_f16_mx, NULL, NULL },
                { NULL, gen_helper_vfmmacc_vv_bf16_bf16_f16_mx, NULL, NULL }
            },
            /* altfmt_b = 1 */
            {
                { NULL, NULL, NULL, NULL },
                { NULL, gen_helper_vfmmacc_vv_bf16_mx, NULL, NULL }
            }
        }
    };
    return zvvmm_fmacc_trans(s, a, fns, mx_fns, ext_offsets, 1);
}

static bool trans_vfwmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 (same) */
            {
                { gen_helper_vfwmmacc_vv_e4m3_e2m1,
                  gen_helper_vfwmmacc_vv_f16_e4m3,
                  gen_helper_vfwmmacc_vv_f32_f16,
                  gen_helper_vfwmmacc_vv_f64_f32 },
                { gen_helper_vfwmmacc_vv_e5m2_e2m1,
                  gen_helper_vfwmmacc_vv_bf16_e4m3,
                  NULL, NULL }
            },
            /* altfmt_b = 1 (mixed: A=e2m1/e4m3/f16, B=e5m2/bf16; E3M0 reserved) */
            {
                { NULL,
                  gen_helper_vfwmmacc_vv_f16_e4m3_e5m2,
                  gen_helper_vfwmmacc_vv_f32_f16_bf16, NULL },
                { NULL,
                  gen_helper_vfwmmacc_vv_bf16_e4m3_e5m2,
                  NULL, NULL }
            }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0 (mixed: A=e5m2/bf16, B=e4m3/f16; E3M0 reserved) */
            {
                { NULL,
                  gen_helper_vfwmmacc_vv_f16_e5m2_e4m3,
                  gen_helper_vfwmmacc_vv_f32_bf16_f16, NULL },
                { NULL,
                  gen_helper_vfwmmacc_vv_bf16_e5m2_e4m3,
                  NULL, NULL }
            },
            /* altfmt_b = 1 (same; E3M0 reserved) */
            {
                { NULL,
                  gen_helper_vfwmmacc_vv_f16_e5m2,
                  gen_helper_vfwmmacc_vv_f32_bf16, NULL },
                { NULL,
                  gen_helper_vfwmmacc_vv_bf16_e5m2,
                  NULL, NULL }
            }
        }
    };
    static const uint32_t ext_offsets[2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt = 0 */
            { CPU_CFG_OFFSET(ext_zvvfmmofp4opf8), CPU_CFG_OFFSET(ext_zvvfmmofp8h),
              CPU_CFG_OFFSET(ext_zvvfmmhf),       CPU_CFG_OFFSET(ext_zvvfmmfd) },
            /* altfmt = 1 */
            { CPU_CFG_OFFSET(ext_zvvfmmofp4opf8), CPU_CFG_OFFSET(ext_zvvfmmofp8bf16),
              0, 0 }
        },
        /* altfmt_a = 1 (sew=0 is E3M0, now reserved; use 0 to block it) */
        {
            /* altfmt = 0 */
            { 0, CPU_CFG_OFFSET(ext_zvvfmmofp8h),
              CPU_CFG_OFFSET(ext_zvvfmmbf16f), 0 },
            /* altfmt = 1 */
            { 0, CPU_CFG_OFFSET(ext_zvvfmmofp8bf16),
              0, 0 }
        }
    };
    static gen_helper_vmmacc * const mx_fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 */
            {
                { gen_helper_vfwmmacc_vv_e4m3_e2m1_mx,
                  gen_helper_vfwmmacc_vv_f16_e4m3_mx,
                  gen_helper_vfwmmacc_vv_f32_f16_mx,
                  gen_helper_vfwmmacc_vv_f64_f32_mx },
                { gen_helper_vfwmmacc_vv_e5m2_e2m1_mx,
                  gen_helper_vfwmmacc_vv_bf16_e4m3_mx,
                  NULL, NULL }
            },
            /* altfmt_b = 1 (E3M0 B reserved) */
            {
                { NULL,
                  gen_helper_vfwmmacc_vv_f16_e4m3_e5m2_mx,
                  gen_helper_vfwmmacc_vv_f32_f16_bf16_mx, NULL },
                { NULL,
                  gen_helper_vfwmmacc_vv_bf16_e4m3_e5m2_mx,
                  NULL, NULL }
            }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0 (E3M0 A reserved) */
            {
                { NULL,
                  gen_helper_vfwmmacc_vv_f16_e5m2_e4m3_mx,
                  gen_helper_vfwmmacc_vv_f32_bf16_f16_mx, NULL },
                { NULL,
                  gen_helper_vfwmmacc_vv_bf16_e5m2_e4m3_mx,
                  NULL, NULL }
            },
            /* altfmt_b = 1 (E3M0 reserved) */
            {
                { NULL,
                  gen_helper_vfwmmacc_vv_f16_e5m2_mx,
                  gen_helper_vfwmmacc_vv_f32_bf16_mx, NULL },
                { NULL,
                  gen_helper_vfwmmacc_vv_bf16_e5m2_mx,
                  NULL, NULL }
            }
        }
    };
    return zvvmm_fmacc_trans(s, a, fns, mx_fns, ext_offsets, 2);
}

static bool trans_vfqmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 (same) */
            {
                { NULL, gen_helper_vfqmmacc_vv_f16_e2m1,
                  gen_helper_vfqmmacc_vv_f32_e4m3,
                  gen_helper_vfqmmacc_vv_f64_f16 },
                { NULL, gen_helper_vfqmmacc_vv_bf16_e2m1, NULL, NULL }
            },
            /* altfmt_b = 1 (E3M0 B reserved) */
            {
                { NULL, NULL,
                  gen_helper_vfqmmacc_vv_f32_e4m3_e5m2,
                  gen_helper_vfqmmacc_vv_f64_f16_bf16 },
                { NULL, NULL, NULL, NULL }
            }
        },
        /* altfmt_a = 1 (sew=1 E3M0 A reserved) */
        {
            /* altfmt_b = 0 (E3M0 A reserved) */
            {
                { NULL, NULL,
                  gen_helper_vfqmmacc_vv_f32_e5m2_e4m3,
                  gen_helper_vfqmmacc_vv_f64_bf16_f16 },
                { NULL, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 (E3M0 A+B reserved) */
            {
                { NULL, NULL,
                  gen_helper_vfqmmacc_vv_f32_e5m2,
                  gen_helper_vfqmmacc_vv_f64_bf16 },
                { NULL, NULL, NULL, NULL }
            }
        }
    };
    static const uint32_t ext_offsets[2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt = 0 */
            { 0, CPU_CFG_OFFSET(ext_zvvfmmofp4h),
              CPU_CFG_OFFSET(ext_zvvfmmofp8w), CPU_CFG_OFFSET(ext_zvvfmmhd) },
            /* altfmt = 1 */
            { 0, CPU_CFG_OFFSET(ext_zvvfmmofp4bf16), 0, 0 }
        },
        /* altfmt_a = 1 (sew=1 is E3M0, now reserved; use 0 to block it) */
        {
            /* altfmt = 0 */
            { 0, 0,
              CPU_CFG_OFFSET(ext_zvvfmmofp8w), CPU_CFG_OFFSET(ext_zvvfmmbf16d) },
            /* altfmt = 1 */
            { 0, 0, 0, 0 }
        }
    };
    static gen_helper_vmmacc * const mx_fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 */
            {
                { NULL, gen_helper_vfqmmacc_vv_f16_e2m1_mx,
                  gen_helper_vfqmmacc_vv_f32_e4m3_mx,
                  gen_helper_vfqmmacc_vv_f64_f16_mx },
                { NULL, gen_helper_vfqmmacc_vv_bf16_e2m1_mx, NULL, NULL }
            },
            /* altfmt_b = 1 (E3M0 B reserved) */
            {
                { NULL, NULL,
                  gen_helper_vfqmmacc_vv_f32_e4m3_e5m2_mx,
                  gen_helper_vfqmmacc_vv_f64_f16_bf16_mx },
                { NULL, NULL, NULL, NULL }
            }
        },
        /* altfmt_a = 1 (E3M0 A reserved) */
        {
            /* altfmt_b = 0 */
            {
                { NULL, NULL,
                  gen_helper_vfqmmacc_vv_f32_e5m2_e4m3_mx,
                  gen_helper_vfqmmacc_vv_f64_bf16_f16_mx },
                { NULL, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 */
            {
                { NULL, NULL,
                  gen_helper_vfqmmacc_vv_f32_e5m2_mx,
                  gen_helper_vfqmmacc_vv_f64_bf16_mx },
                { NULL, NULL, NULL, NULL }
            }
        }
    };
    return zvvmm_fmacc_trans(s, a, fns, mx_fns, ext_offsets, 4);
}

static bool trans_vf8wmmacc_vv(DisasContext *s, arg_rmrr *a)
{
    static gen_helper_vmmacc * const fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 (same: E2M1/E4M3) */
            {
                { NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f32_e2m1,
                  gen_helper_vf8wmmacc_vv_f64_e4m3 },
                { NULL, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 (mixed: A=E4M3, B=E5M2 at SEW=64) */
            {
                { NULL, NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f64_e4m3_e5m2 },
                { NULL, NULL, NULL, NULL }
            }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0 (mixed: A=E5M2, B=E4M3 at SEW=64) */
            {
                { NULL, NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f64_e5m2_e4m3 },
                { NULL, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 (same: E5M2 at SEW=64) */
            {
                { NULL, NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f64_e5m2 },
                { NULL, NULL, NULL, NULL }
            }
        }
    };
    static gen_helper_vmmacc * const mx_fns[2][2][2][4] = {
        /* altfmt_a = 0 */
        {
            /* altfmt_b = 0 */
            {
                { NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f32_e2m1_mx,
                  gen_helper_vf8wmmacc_vv_f64_e4m3_mx },
                { NULL, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 (mixed at SEW=64: A=E4M3, B=E5M2) */
            {
                { NULL, NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f64_e4m3_e5m2_mx },
                { NULL, NULL, NULL, NULL }
            }
        },
        /* altfmt_a = 1 */
        {
            /* altfmt_b = 0 (mixed at SEW=64: A=E5M2, B=E4M3) */
            {
                { NULL, NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f64_e5m2_e4m3_mx },
                { NULL, NULL, NULL, NULL }
            },
            /* altfmt_b = 1 (same E5M2 at SEW=64) */
            {
                { NULL, NULL, NULL,
                  gen_helper_vf8wmmacc_vv_f64_e5m2_mx },
                { NULL, NULL, NULL, NULL }
            }
        }
    };
    static const uint32_t ext_offsets[2][2][4] = {
        { { 0, 0, CPU_CFG_OFFSET(ext_zvvfmmofp4w),
            CPU_CFG_OFFSET(ext_zvvfmmofp8d) },
          { 0, 0, CPU_CFG_OFFSET(ext_zvvfmmofp4w),
            CPU_CFG_OFFSET(ext_zvvfmmofp8d) } },
        { { 0, 0, 0, CPU_CFG_OFFSET(ext_zvvfmmofp8d) },
          { 0, 0, 0, CPU_CFG_OFFSET(ext_zvvfmmofp8d) } }
    };
    return zvvmm_fmacc_trans(s, a, fns, mx_fns, ext_offsets, 8);
}
