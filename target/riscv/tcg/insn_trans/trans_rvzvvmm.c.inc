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
 * W products (G = 1, psm = 0, rnd = frm):
 *
 *   S = exact sum of the W products of the group
 *   *c_ptr = round(*c_ptr + round(S * 2^scale_exp))
 *
 * FA, FB: MXF_* formats of the A and B elements.  TS: suffix of the C
 * format (e4m3, e5m2, f16, bf16, f32, f64) that selects the mx_*_TS
 * helpers.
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
                    MXSum sum = mx_group_sum(FA, FB, a, b, widening,    \
                                             scale_exp, fs);            \
                    c_elem = mx_add_##TS(c_elem,                        \
                                         mx_round_##TS(&sum, fs), fs);  \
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
                    MXSum sum = mx_group_sum(MXF_E2M1, MXF_E2M1, a, b,  \
                                             widening, scale_exp, fs);  \
                    c_elem = mx_add_##TS(c_elem,                        \
                                         mx_round_##TS(&sum, fs), fs);  \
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
 * each group (FP inputs) or block (integer inputs), which is then rounded
 * once to the C format and added to C:
 *
 *   C = round(C + round(sum * 2^scale_exp))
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

/* Default NaN of the C format, for an E8M0 NaN scale. */
static inline uint8_t mx_nan_e4m3(float_status *fs)
{
    return float32_to_e4m3_with_nan(float32_default_nan(fs), fs);
}

static inline uint8_t mx_nan_e5m2(float_status *fs)
{
    return float32_to_float8_e5m2(float32_default_nan(fs), false, fs);
}

static inline uint16_t mx_nan_f16(float_status *fs)
{
    return float16_default_nan(fs);
}

static inline uint16_t mx_nan_bf16(float_status *fs)
{
    return bfloat16_default_nan(fs);
}

static inline uint32_t mx_nan_f32(float_status *fs)
{
    return float32_default_nan(fs);
}

static inline uint64_t mx_nan_f64(float_status *fs)
{
    return float64_default_nan(fs);
}

/*
 * Exact group sum (psm = 0) of the floating-point MX forms.
 *
 * A group is one sub-dot-product: the W products a[k] * b[k] of
 * consecutive k.  Each product and their sum are exact; only special
 * values raise a flag (NV for a signaling NaN input, 0 * inf and
 * inf - inf).  The combined E8M0 exponent is then applied exactly, and
 * the value is rounded once to the C format with frm by mx_round_*().
 *
 * The rounding goes through float128: the exact scaled sum is truncated
 * to 113 bits with round-to-odd (a sticky bit in the last place).  113
 * bits are more than 2p + 2 for every C format (p <= 53), so rounding
 * that value to the C format gives the same result and the same flags
 * as rounding the exact value.
 */
enum {
    MXF_E2M1, MXF_E4M3, MXF_E5M2, MXF_F16, MXF_BF16, MXF_F32, MXF_F64,
};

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

/* Decode one input element; *nv is set for a signaling NaN. */
static void mx_decode(int fmt, uint64_t v, int *cls, bool *sign,
                      uint64_t *m, int *e, bool *nv)
{
    static const struct {
        uint8_t ebits, mbits;
    } f[] = {
        [MXF_E2M1] = { 2, 1 },  [MXF_E4M3] = { 4, 3 },
        [MXF_E5M2] = { 5, 2 },  [MXF_F16]  = { 5, 10 },
        [MXF_BF16] = { 8, 7 },  [MXF_F32]  = { 8, 23 },
        [MXF_F64]  = { 11, 52 },
    };
    const int eb = f[fmt].ebits, mb = f[fmt].mbits;
    const int bias = (1 << (eb - 1)) - 1;
    const uint64_t frac = extract64(v, 0, mb);
    const uint64_t exp = extract64(v, mb, eb);
    const uint64_t exp_max = (1u << eb) - 1;

    *sign = extract64(v, mb + eb, 1);
    *cls = MXV_FIN;
    if (fmt == MXF_E4M3) {
        /* E4M3 has no infinity and one NaN encoding, S.1111.111. */
        if (exp == exp_max && frac == MAKE_64BIT_MASK(0, mb)) {
            *cls = MXV_NAN;
            return;
        }
    } else if (fmt != MXF_E2M1 && exp == exp_max) {
        if (frac == 0) {
            *cls = MXV_INF;
            return;
        }
        *cls = MXV_NAN;
        /* OFP8 NaNs are quiet. */
        if (fmt != MXF_E5M2 && !extract64(frac, mb - 1, 1)) {
            *nv = true;
        }
        return;
    }
    if (exp == 0) {
        *m = frac;
        *e = 1 - bias - mb;
    } else {
        *m = frac | (1ull << mb);
        *e = (int)exp - bias - mb;
    }
}

/* Two's complement accumulator, wide enough for W products of F32. */
#define MX_ACC_LIMBS 12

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

static MXSum mx_group_sum(int fa, int fb, const uint64_t *a,
                          const uint64_t *b, int n, int scale_exp,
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

        mx_decode(fa, a[k], &ca, &sa, &ma, &ea, &nv);
        mx_decode(fb, b[k], &cb, &sb, &mb, &eb, &nv);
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
    r.sign = acc[MX_ACC_LIMBS - 1] >> 63;
    if (r.sign) {
        uint64_t carry = 1;

        for (int i = 0; i < MX_ACC_LIMBS; i++) {
            acc[i] = ~acc[i] + carry;
            carry = carry && acc[i] == 0;
        }
    }

    int top = MX_ACC_LIMBS - 1;
    while (top >= 0 && !acc[top]) {
        top--;
    }
    if (top < 0) {
        /*
         * An exact zero keeps the sign of zero products that all have
         * the same sign; otherwise it is +0, or -0 when rounding down
         * (IEEE 754 6.3).
         */
        r.sign = zeros_agree ? zero_sign
                 : get_float_rounding_mode(fs) == float_round_down;
        r.v = make_float128((uint64_t)r.sign << 63, 0);
        return r;
    }

    /* Leading one at bit msb; keep 113 bits, round to odd. */
    const int msb = top * 64 + 63 - clz64(acc[top]);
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
    float_status rto = *fs;

    if (s->cls == MXV_INF) {
        return float64_set_sign(float64_infinity, s->sign);
    }
    set_float_rounding_mode(float_round_to_odd, &rto);
    return float128_to_float64(s->v, &rto);
}

static float32 mx_sum_to_f32_rto(const MXSum *s, float_status *fs)
{
    float_status rto = *fs;

    set_float_rounding_mode(float_round_to_odd, &rto);
    return float64_to_float32(mx_sum_to_f64_rto(s, fs), &rto);
}

/* round(S) to the C format with frm: the only rounding of S. */
static inline uint8_t mx_round_e4m3(const MXSum *s, float_status *fs)
{
    if (s->cls == MXV_NAN) {
        return mx_nan_e4m3(fs);
    }
    return float32_to_e4m3_with_nan(mx_sum_to_f32_rto(s, fs), fs);
}

static inline uint8_t mx_round_e5m2(const MXSum *s, float_status *fs)
{
    if (s->cls == MXV_NAN) {
        return mx_nan_e5m2(fs);
    }
    return float32_to_float8_e5m2(mx_sum_to_f32_rto(s, fs), false, fs);
}

static inline uint16_t mx_round_f16(const MXSum *s, float_status *fs)
{
    if (s->cls == MXV_NAN) {
        return mx_nan_f16(fs);
    }
    return float64_to_float16(mx_sum_to_f64_rto(s, fs), true, fs);
}

static inline uint16_t mx_round_bf16(const MXSum *s, float_status *fs)
{
    if (s->cls == MXV_NAN) {
        return mx_nan_bf16(fs);
    }
    return float64_to_bfloat16(mx_sum_to_f64_rto(s, fs), fs);
}

static inline uint32_t mx_round_f32(const MXSum *s, float_status *fs)
{
    if (s->cls == MXV_NAN) {
        return mx_nan_f32(fs);
    }
    return float64_to_float32(mx_sum_to_f64_rto(s, fs), fs);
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

/* round(c + s) in the C format; OFP8 has no add, s * 1.0 is exact. */
#define MX_ONE_E4M3  0x38
#define MX_ONE_E5M2  0x3C

static inline uint8_t mx_add_e4m3(uint8_t c, uint8_t s, float_status *fs)
{
    return float8_e4m3_muladd(s, MX_ONE_E4M3, c, 0, fs);
}

static inline uint8_t mx_add_e5m2(uint8_t c, uint8_t s, float_status *fs)
{
    return float8_e5m2_muladd(s, MX_ONE_E5M2, c, 0, fs);
}

static inline uint16_t mx_add_f16(uint16_t c, uint16_t s, float_status *fs)
{
    return float16_add(c, s, fs);
}

static inline uint16_t mx_add_bf16(uint16_t c, uint16_t s, float_status *fs)
{
    return bfloat16_add(c, s, fs);
}

static inline uint32_t mx_add_f32(uint32_t c, uint32_t s, float_status *fs)
{
    return float32_add(c, s, fs);
}

static inline uint64_t mx_add_f64(uint64_t c, uint64_t s, float_status *fs)
{
    return float64_add(c, s, fs);
}

/* MXINT: round(ip * 2^e) to the C format from the exact integer sum. */
static inline uint16_t mx_from_int_f16(int64_t ip, int e, float_status *fs)
{
    return int64_to_float16_scalbn(ip, e, fs);
}

static inline uint16_t mx_from_int_bf16(int64_t ip, int e, float_status *fs)
{
    return int64_to_bfloat16_scalbn(ip, e, fs);
}

static inline uint32_t mx_from_int_f32(int64_t ip, int e, float_status *fs)
{
    return int64_to_float32_scalbn(ip, e, fs);
}

static inline uint64_t mx_from_int_f64(int64_t ip, int e, float_status *fs)
{
    return int64_to_float64_scalbn(ip, e, fs);
}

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
        MXF_E4M3, MXF_E4M3, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_mx, uint8_t, uint8_t,
        MXF_E5M2, MXF_E5M2, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_from_e4m3_mx, uint8_t, uint8_t,
        MXF_E4M3, MXF_E4M3, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_from_e5m2_mx, uint8_t, uint8_t,
        MXF_E5M2, MXF_E5M2, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_e4m3_e5m2_mx, uint8_t, uint8_t,
        MXF_E4M3, MXF_E5M2, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_e4m3_e5m2_mx, uint8_t, uint8_t,
        MXF_E4M3, MXF_E5M2, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_e5m2_e4m3_mx, uint8_t, uint8_t,
        MXF_E5M2, MXF_E4M3, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_e5m2_e4m3_mx, uint8_t, uint8_t,
        MXF_E5M2, MXF_E4M3, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_mx, uint16_t, uint16_t,
        MXF_F16, MXF_F16, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_mx, uint16_t, uint16_t,
        MXF_BF16, MXF_BF16, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_f16_bf16_mx, uint16_t, uint16_t,
        MXF_F16, MXF_BF16, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_f16_bf16_mx, uint16_t,
        uint16_t, MXF_F16, MXF_BF16, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_bf16_f16_mx, uint16_t, uint16_t,
        MXF_BF16, MXF_F16, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_bf16_f16_mx, uint16_t,
        uint16_t, MXF_BF16, MXF_F16, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f32_mx, uint32_t, uint32_t,
        MXF_F32, MXF_F32, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f64_mx, uint64_t, uint64_t,
        MXF_F64, MXF_F64, f64)

/* vfwmmacc MX widening (byte-aligned inputs) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e4m3_mx, uint16_t, uint8_t,
        MXF_E4M3, MXF_E4M3, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e4m3_mx, uint16_t, uint8_t,
        MXF_E4M3, MXF_E4M3, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e5m2_mx, uint16_t, uint8_t,
        MXF_E5M2, MXF_E5M2, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e5m2_mx, uint16_t, uint8_t,
        MXF_E5M2, MXF_E5M2, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e4m3_e5m2_mx, uint16_t,
        uint8_t, MXF_E4M3, MXF_E5M2, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e4m3_e5m2_mx, uint16_t,
        uint8_t, MXF_E4M3, MXF_E5M2, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e5m2_e4m3_mx, uint16_t,
        uint8_t, MXF_E5M2, MXF_E4M3, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e5m2_e4m3_mx, uint16_t,
        uint8_t, MXF_E5M2, MXF_E4M3, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_f16_mx, uint32_t, uint16_t,
        MXF_F16, MXF_F16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_bf16_mx, uint32_t, uint16_t,
        MXF_BF16, MXF_BF16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_f16_bf16_mx, uint32_t,
        uint16_t, MXF_F16, MXF_BF16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_bf16_f16_mx, uint32_t,
        uint16_t, MXF_BF16, MXF_F16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f64_f32_mx, uint64_t, uint32_t,
        MXF_F32, MXF_F32, f64)

/* vfwmmacc MX 4-bit inputs (E2M1 only) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfwmmacc_vv_e4m3_e2m1_mx, uint8_t,
        tile_extract_uint4, tile_extract_uint4, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfwmmacc_vv_e5m2_e2m1_mx, uint8_t,
        tile_extract_uint4, tile_extract_uint4, e5m2)

/* vfqmmacc MX quad-widening (byte-aligned inputs) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e4m3_mx, uint32_t, uint8_t,
        MXF_E4M3, MXF_E4M3, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e5m2_mx, uint32_t, uint8_t,
        MXF_E5M2, MXF_E5M2, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e4m3_e5m2_mx, uint32_t,
        uint8_t, MXF_E4M3, MXF_E5M2, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e5m2_e4m3_mx, uint32_t,
        uint8_t, MXF_E5M2, MXF_E4M3, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_f16_mx, uint64_t, uint16_t,
        MXF_F16, MXF_F16, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_bf16_mx, uint64_t, uint16_t,
        MXF_BF16, MXF_BF16, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_f16_bf16_mx, uint64_t,
        uint16_t, MXF_F16, MXF_BF16, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_bf16_f16_mx, uint64_t,
        uint16_t, MXF_BF16, MXF_F16, f64)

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
        MXF_E4M3, MXF_E4M3, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e5m2_mx, uint64_t, uint8_t,
        MXF_E5M2, MXF_E5M2, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e4m3_e5m2_mx, uint64_t,
        uint8_t, MXF_E4M3, MXF_E5M2, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e5m2_e4m3_mx, uint64_t,
        uint8_t, MXF_E5M2, MXF_E4M3, f64)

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
