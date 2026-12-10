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
 * (microscaling).  For each output element (i,j) and each scale block s,
 * the E8M0 scale pairs are read from v0[i*R + s] (scale_A = [7:0]) and
 * v0[j*R + s] (scale_B = [15:8]).  Their unbiased exponents are added as
 * integers, and the sum is applied exactly to each sub-dot-product of the
 * block before it is added to C:
 *
 *   sc_exp = (scale_A - 127) + (scale_B - 127)
 *   for each sub-dot-product of the block:
 *     *c_ptr = round(*c_ptr + (sum of a[k] × b[k]) × 2^sc_exp)
 *
 * FA, FB and FC are as for GEN_ZVVMM_VFMMACC_VV.
 */
#define GEN_ZVVMM_VFMMACC_VV_MX(NAME, TD, T1, T2, TX1, TX2, FA, FB, FC) \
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
                int sc_exp;                                             \
                                                                        \
                /*                                                      \
                 * A NaN scale forces this output element to the        \
                 * default NaN and ends its evaluation: the products    \
                 * of this and of later blocks are not evaluated and    \
                 * raise no flags.  Combining the scales raises none    \
                 * either.                                              \
                 */                                                     \
                if (!mx_scale_exp(pa, pb, &sc_exp)) {                   \
                    c_elem = mm_nan_##FC(fs);                           \
                    break;                                              \
                }                                                       \
                                                                        \
                /*                                                      \
                 * One update of C per sub-dot-product of W products,   \
                 * scaled exactly.  A block holds a multiple of W       \
                 * products, so no sub-dot-product crosses a block.     \
                 */                                                     \
                int k_start = s * block_size;                           \
                int k_end = MIN(k_start + block_size, k_eff);           \
                for (int k = k_start; k < k_end; k += widening) {       \
                    MMSum sum;                                          \
                                                                        \
                    mm_sum_init(&sum);                                  \
                    for (int w = k; w < k + widening; ++w) {            \
                        tile_ab_regoffset(i, w, lambda, widening,       \
                                       &regoff, &elemoff);              \
                        TX1 a = ((T1 *)(vs1 + regoff * vlenb))          \
                                 [ELEM_H(elemoff, sizeof(T1))];         \
                                                                        \
                        tile_ab_regoffset(j, w, lambda, widening,       \
                                       &regoff, &elemoff);              \
                        TX2 b = ((T2 *)(vs2 + regoff * vlenb))          \
                                 [ELEM_H(elemoff, sizeof(T2))];         \
                                                                        \
                        mm_sum_mul(&sum, mm_in_##FA(a, fs),             \
                                   mm_in_##FB(b, fs), sc_exp, fs);      \
                    }                                                   \
                    c_elem = mm_acc_##FC(&sum, c_elem, fs);             \
                }                                                       \
            }                                                           \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * Microscaling 4-bit variant: nibble-packed inputs (E2M1 only; E3M0 reserved).
 * Scale loading from v0 uses the same logic as GEN_ZVVMM_VFMMACC_VV_MX.
 */
#define GEN_ZVVMM_VFMMACC_VV_MX_4BIT(NAME, TD, TEXTA, TEXTB,           \
                                       EXTA, EXTB, FA, FB, FC)          \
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
                int sc_exp;                                             \
                                                                        \
                /*                                                      \
                 * A NaN scale forces this output element to the        \
                 * default NaN and ends its evaluation: the products    \
                 * of this and of later blocks are not evaluated and    \
                 * raise no flags.  Combining the scales raises none    \
                 * either.                                              \
                 */                                                     \
                if (!mx_scale_exp(pa, pb, &sc_exp)) {                   \
                    c_elem = mm_nan_##FC(fs);                           \
                    break;                                              \
                }                                                       \
                                                                        \
                /*                                                      \
                 * One update of C per sub-dot-product of W products,   \
                 * scaled exactly.  A block holds a multiple of W       \
                 * products, so no sub-dot-product crosses a block.     \
                 */                                                     \
                int k_start = blk * block_size;                         \
                int k_end = MIN(k_start + block_size, k_eff);           \
                for (int k = k_start; k < k_end; k += widening) {       \
                    MMSum sum;                                          \
                                                                        \
                    mm_sum_init(&sum);                                  \
                    for (int w = k; w < k + widening; ++w) {            \
                        TEXTA a = EXTA(vs1, vlenb,                      \
                            i, w, lambda, widening);                    \
                        TEXTB b = EXTB(vs2, vlenb,                      \
                            j, w, lambda, widening);                    \
                                                                        \
                        mm_sum_mul(&sum, mm_in_##FA(a, fs),             \
                                   mm_in_##FB(b, fs), sc_exp, fs);      \
                    }                                                   \
                    c_elem = mm_acc_##FC(&sum, c_elem, fs);             \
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
 * GEN_ZVVMM_VFIMMACC_VV — MXINT: byte-aligned integer inputs, FP accumulator,
 * E8M0 microscaled (vm=0, ext_zvvfmmmx).  For each output element (i,j):
 *
 *   ip = 0; for k: ip += (INT_ACC)a[k] * (INT_ACC)b[k]  (integer, exact)
 *   sc_exp = (scale_A - 127) + (scale_B - 127)
 *   p  = ip × 2^sc_exp, rounded to TD with frm
 *   *c = *c + p, rounded to TD with frm
 *
 * FMT names the accumulator format of type TD (f16, bf16, f32 or f64) and
 * selects mx_acc_int_FMT and mm_nan_FMT.
 */
#define GEN_ZVVMM_VFIMMACC_VV(NAME, TD, TA, TB, INT_ACC, FMT)           \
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
                int sc_exp;                                             \
                                                                        \
                /*                                                      \
                 * A NaN scale forces this output element to the        \
                 * default NaN and ends its evaluation: the products    \
                 * of this and of later blocks are not evaluated and    \
                 * raise no flags.  Combining the scales raises none    \
                 * either.                                              \
                 */                                                     \
                if (!mx_scale_exp(pa, pb, &sc_exp)) {                   \
                    c_elem = mm_nan_##FMT(fs);                          \
                    break;                                              \
                }                                                       \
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
                /* c_elem += round(ip × 2^sc_exp) */                    \
                c_elem = mx_acc_int_##FMT(c_elem, ip, sc_exp, fs);      \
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
                                    EXTA, EXTB, FMT)                     \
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
                int sc_exp;                                             \
                                                                        \
                /*                                                      \
                 * A NaN scale forces this output element to the        \
                 * default NaN and ends its evaluation: the products    \
                 * of this and of later blocks are not evaluated and    \
                 * raise no flags.  Combining the scales raises none    \
                 * either.                                              \
                 */                                                     \
                if (!mx_scale_exp(pa, pb, &sc_exp)) {                   \
                    c_elem = mm_nan_##FMT(fs);                          \
                    break;                                              \
                }                                                       \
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
                /* c_elem += round(ip × 2^sc_exp) */                    \
                c_elem = mx_acc_int_##FMT(c_elem, ip, sc_exp, fs);      \
            }                                                           \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * GEN_ZVVMM_VFMMACC_VV — floating-point multiply-accumulate, vm=1.
 * FA, FB and FC name the formats of A, B and C (e4m3, e5m2, f16, bf16, f32
 * or f64) and select mm_in_FA, mm_in_FB and mm_acc_FC.  Each sub-dot-product
 * of W products is summed exactly and added to C with one rounding:
 *
 *   for each sub-dot-product: *c_ptr = round(*c_ptr + sum of a[k] × b[k])
 */
#define GEN_ZVVMM_VFMMACC_VV(NAME, TD, T1, T2, TX1, TX2, FA, FB, FC)   \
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
            /* One update of C per sub-dot-product of W products */     \
            for (int k = 0; k < k_eff; k += widening) {                 \
                MMSum sum;                                              \
                                                                        \
                mm_sum_init(&sum);                                      \
                for (int w = k; w < k + widening; ++w) {                \
                    /* A[i,w]: row i of the A group */                  \
                    tile_ab_regoffset(i, w, lambda, widening,           \
                                   &regoff, &elemoff);                  \
                    TX1 a = ((T1 *)(vs1 + regoff * vlenb))              \
                             [ELEM_H(elemoff, sizeof(T1))];             \
                                                                        \
                    /* B[w,j]: row j of the B^T group */                \
                    tile_ab_regoffset(j, w, lambda, widening,           \
                                   &regoff, &elemoff);                  \
                    TX2 b = ((T2 *)(vs2 + regoff * vlenb))              \
                             [ELEM_H(elemoff, sizeof(T2))];             \
                                                                        \
                    mm_sum_mul(&sum, mm_in_##FA(a, fs),                 \
                               mm_in_##FB(b, fs), 0, fs);               \
                }                                                       \
                c_elem = mm_acc_##FC(&sum, c_elem, fs);                 \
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
 * nibble order (same layout as Int4).  FA, FB and FC are as for
 * GEN_ZVVMM_VFMMACC_VV.
 */
#define GEN_ZVVMM_VFMMACC_VV_4BIT(NAME, TD, TEXTA, TEXTB, EXTA, EXTB,   \
                                  FA, FB, FC)                           \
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
            /* One update of C per sub-dot-product of W products */     \
            for (int k = 0; k < k_eff; k += widening) {                 \
                MMSum sum;                                              \
                                                                        \
                mm_sum_init(&sum);                                      \
                for (int w = k; w < k + widening; ++w) {                \
                    /* A[i,w]: row i of the A group */                  \
                    TEXTA a = EXTA(vs1, vlenb,                          \
                        i, w, lambda, widening);                        \
                                                                        \
                    /* B[w,j]: row j of the B^T group */                \
                    TEXTB b = EXTB(vs2, vlenb,                          \
                        j, w, lambda, widening);                        \
                                                                        \
                    mm_sum_mul(&sum, mm_in_##FA(a, fs),                 \
                               mm_in_##FB(b, fs), 0, fs);               \
                }                                                       \
                c_elem = mm_acc_##FC(&sum, c_elem, fs);                 \
            }                                                           \
                                                                        \
            *c_elem_ptr = c_elem;                                       \
        }                                                               \
    }                                                                   \
}

/*
 * E8M0 block scales for microscaling.
 *
 * E8M0 is an 8-bit biased exponent (bias 127) without sign or mantissa:
 * it encodes the powers of two from 2^-127 to 2^127, and 0xFF encodes NaN.
 * The unbiased exponents of the two paired scales are added as integers
 * and the sum, between -254 and 254, is applied exactly to the partial sum
 * of the block.  Neither scale nor their product is rounded to a
 * floating-point format, and combining them raises no flags.
 *
 * Returns false if either scale is NaN.
 */
static bool mx_scale_exp(uint16_t pair_a, uint16_t pair_b, int *exp)
{
    uint8_t scale_a = pair_a & 0xFF;
    uint8_t scale_b = pair_b >> 8;

    if (scale_a == 0xFF || scale_b == 0xFF) {
        return false;
    }
    *exp = scale_a + scale_b - 254;
    return true;
}

/*
 * Operand formats of the floating-point multiply-accumulates.
 *
 * mm_in_FMT converts an operand to float64, which holds every value of
 * the other formats exactly.  mm_out_FMT rounds a float64 to the
 * accumulator format with frm, and mm_nan_FMT is its default NaN.
 */
static float64 mm_in_e2m1(uint32_t a, float_status *fs)
{
    return float16_to_float64(
        float4_e2m1_to_float16(make_float4_e2m1(a), fs), true, fs);
}

static float64 mm_in_e4m3(uint8_t a, float_status *fs)
{
    return float8_e4m3_to_float64(a, fs);
}

static float64 mm_in_e5m2(uint8_t a, float_status *fs)
{
    return float8_e5m2_to_float64(a, fs);
}

static float64 mm_in_f16(uint16_t a, float_status *fs)
{
    return float16_to_float64(a, true, fs);
}

static float64 mm_in_bf16(uint16_t a, float_status *fs)
{
    return bfloat16_to_float64(a, fs);
}

static float64 mm_in_f32(uint32_t a, float_status *fs)
{
    return float32_to_float64(a, fs);
}

static float64 mm_in_f64(uint64_t a, float_status *fs)
{
    /* The conversions above raise this flag themselves. */
    if (float64_is_signaling_nan(a, fs)) {
        float_raise(float_flag_invalid, fs);
    }
    return a;
}

/*
 * There is no direct conversion from float64 to the 8-bit formats.  Go
 * through float32 with round-to-odd, which keeps a sticky bit for what
 * was shifted out, so that the conversion from float32 is the only
 * rounding and the only source of flags.
 */
static float32 mm_f64_to_f32_rto(float64 a, float_status *fs)
{
    float_status rto = *fs;

    set_float_rounding_mode(float_round_to_odd, &rto);
    return float64_to_float32(a, &rto);
}

static uint8_t mm_out_e4m3(float64 a, float_status *fs)
{
    return float32_to_e4m3_with_nan(mm_f64_to_f32_rto(a, fs), fs);
}

static uint8_t mm_out_e5m2(float64 a, float_status *fs)
{
    return float32_to_float8_e5m2(mm_f64_to_f32_rto(a, fs), false, fs);
}

static uint16_t mm_out_f16(float64 a, float_status *fs)
{
    return float64_to_float16(a, true, fs);
}

static uint16_t mm_out_bf16(float64 a, float_status *fs)
{
    return float64_to_bfloat16(a, fs);
}

static uint32_t mm_out_f32(float64 a, float_status *fs)
{
    return float64_to_float32(a, fs);
}

static uint64_t mm_out_f64(float64 a, float_status *fs)
{
    return a;
}

#define GEN_MM_NAN(FMT, T)                                              \
static T mm_nan_##FMT(float_status *fs)                                 \
{                                                                       \
    return mm_out_##FMT(float64_default_nan(fs), fs);                   \
}

GEN_MM_NAN(e4m3, uint8_t)
GEN_MM_NAN(e5m2, uint8_t)
GEN_MM_NAN(f16,  uint16_t)
GEN_MM_NAN(bf16, uint16_t)
GEN_MM_NAN(f32,  uint32_t)
GEN_MM_NAN(f64,  uint64_t)

/*
 * Exact sum of the products of one sub-dot-product and of the C element.
 *
 * The floating-point multiply-accumulates are modelled with G = 1, psm = 0
 * and rnd = xct: the W products of a sub-dot-product are summed exactly,
 * a microscaled sum is scaled exactly, and the result is added to the C
 * element with a single rounding, C <- round(C + S × 2^exp).
 *
 * The products of BF16, FP32 or FP64 operands span more binary places than
 * any floating-point format can hold exactly, so the terms are added into
 * a fixed-point number, with one array for the positive and one for the
 * negative terms.  Bit 0 has the weight 2^-MM_SUM_BIAS, below the least
 * product of two FP64 subnormals under the smallest scale (2^-2402); the
 * largest product under the largest scale is below 2^2303.
 *
 * NaN operands, invalid products and infinities of opposite sign follow
 * the order of the specification: products in increasing K, then C.  An
 * exact zero has the sign of its terms if they are all zeros of one sign;
 * otherwise it is +0, or -0 when rounding down, as for a fused
 * multiply-add.
 */
#define MM_SUM_LIMBS  80
#define MM_SUM_BIAS   2432

typedef struct MMSum {
    uint64_t pos[MM_SUM_LIMBS];
    uint64_t neg[MM_SUM_LIMBS];
    int lo, hi;         /* limbs in use; none if lo > hi */
    bool nan;
    bool inf, inf_sign;
    bool finite;        /* has a finite nonzero term */
    uint8_t zeros;      /* bit 0: has a +0 term, bit 1: has a -0 term */
} MMSum;

static void mm_sum_init(MMSum *s)
{
    s->lo = MM_SUM_LIMBS;
    s->hi = -1;
    s->nan = false;
    s->inf = false;
    s->inf_sign = false;
    s->finite = false;
    s->zeros = 0;
}

/* Extend the limbs in use to include @limb. */
static void mm_sum_use(MMSum *s, int limb)
{
    g_assert(limb >= 0 && limb < MM_SUM_LIMBS);
    if (s->lo > s->hi) {
        s->lo = s->hi = limb;
        s->pos[limb] = s->neg[limb] = 0;
    }
    while (limb < s->lo) {
        s->lo--;
        s->pos[s->lo] = s->neg[s->lo] = 0;
    }
    while (limb > s->hi) {
        s->hi++;
        s->pos[s->hi] = s->neg[s->hi] = 0;
    }
}

/* Add the finite nonzero term (-1)^sign × (hi:lo) × 2^exp. */
static void mm_sum_term(MMSum *s, bool sign, uint64_t hi, uint64_t lo,
                        int exp)
{
    int limb = (exp + MM_SUM_BIAS) / 64;
    int shift = (exp + MM_SUM_BIAS) % 64;
    uint64_t *sum = sign ? s->neg : s->pos;
    uint64_t term[3];
    bool carry = false;

    g_assert(exp + MM_SUM_BIAS >= 0);
    term[0] = lo << shift;
    term[1] = shift ? lo >> (64 - shift) | hi << shift : hi;
    term[2] = shift ? hi >> (64 - shift) : 0;

    for (int i = 0; i < 3 || carry; i++) {
        mm_sum_use(s, limb + i);
        sum[limb + i] = uadd64_carry(sum[limb + i], i < 3 ? term[i] : 0,
                                     &carry);
    }
    s->finite = true;
}

static void mm_sum_inf(MMSum *s, bool sign, float_status *fs)
{
    if (s->nan) {
        return;
    }
    if (s->inf && s->inf_sign != sign) {
        float_raise(float_flag_invalid, fs);
        s->nan = true;
        return;
    }
    s->inf = true;
    s->inf_sign = sign;
}

/* Split a finite nonzero float64 into an integer and the exponent of 2. */
static uint64_t mm_f64_frac(float64 a, int *exp)
{
    uint64_t frac = extract64(float64_val(a), 0, 52);
    int biased = extract64(float64_val(a), 52, 11);

    if (biased == 0) {
        *exp = -1074;
        return frac;
    }
    *exp = biased - 1075;
    return frac | 1ull << 52;
}

/* Add the exact product a × b × 2^exp. */
static void mm_sum_mul(MMSum *s, float64 a, float64 b, int exp,
                       float_status *fs)
{
    bool sign = float64_is_neg(a) ^ float64_is_neg(b);
    uint64_t hi, lo;
    int exp_a, exp_b;

    if (float64_is_any_nan(a) || float64_is_any_nan(b)) {
        s->nan = true;
    } else if (float64_is_infinity(a) || float64_is_infinity(b)) {
        if (float64_is_zero(a) || float64_is_zero(b)) {
            float_raise(float_flag_invalid, fs);
            s->nan = true;
        } else {
            mm_sum_inf(s, sign, fs);
        }
    } else if (float64_is_zero(a) || float64_is_zero(b)) {
        s->zeros |= 1 << sign;
    } else {
        mulu64(&lo, &hi, mm_f64_frac(a, &exp_a), mm_f64_frac(b, &exp_b));
        mm_sum_term(s, sign, hi, lo, exp_a + exp_b + exp);
    }
}

/* Add the value of the C element. */
static void mm_sum_add(MMSum *s, float64 c, float_status *fs)
{
    bool sign = float64_is_neg(c);
    int exp;

    if (float64_is_any_nan(c)) {
        s->nan = true;
    } else if (float64_is_infinity(c)) {
        mm_sum_inf(s, sign, fs);
    } else if (float64_is_zero(c)) {
        s->zeros |= 1 << sign;
    } else {
        uint64_t frac = mm_f64_frac(c, &exp);
        mm_sum_term(s, sign, 0, frac, exp);
    }
}

/*
 * Reduce a finite sum to (-1)^sign × mant × 2^exp, with mant rounded to
 * odd at @bits bits: the bits below are ORed into its least significant
 * bit.  Returns false if the sum is zero.
 */
static bool mm_sum_reduce(MMSum *s, int bits, bool *sign, uint64_t *mant,
                          int *exp)
{
    uint64_t *big, *small, sticky = 0;
    bool borrow = false;
    int i, msb, low;

    if (!s->finite) {
        return false;
    }
    for (i = s->hi; i > s->lo && s->pos[i] == s->neg[i]; i--) {
        /* find the most significant limb that differs */
    }
    if (s->pos[i] == s->neg[i]) {
        return false;
    }
    *sign = s->pos[i] < s->neg[i];
    big = *sign ? s->neg : s->pos;
    small = *sign ? s->pos : s->neg;
    for (i = s->lo; i <= s->hi; i++) {
        big[i] = usub64_borrow(big[i], small[i], &borrow);
    }

    for (i = s->hi; big[i] == 0; i--) {
        /* find the most significant limb of the magnitude */
    }
    msb = i * 64 + 63 - clz64(big[i]);
    low = MAX(msb - bits + 1, s->lo * 64);
    for (i = s->lo; i < low / 64; i++) {
        sticky |= big[i];
    }
    if (low % 64) {
        sticky |= big[low / 64] & MAKE_64BIT_MASK(0, low % 64);
    }

    *mant = big[low / 64] >> (low % 64);
    if (low % 64 && low / 64 < s->hi) {
        *mant |= big[low / 64 + 1] << (64 - low % 64);
    }
    *mant |= sticky != 0;
    *exp = low - MM_SUM_BIAS;
    return true;
}

/* Handle the sums that are not finite and nonzero. */
static bool mm_sum_special(const MMSum *s, float_status *fs, float64 *r)
{
    if (s->nan) {
        *r = float64_default_nan(fs);
        return true;
    }
    if (s->inf) {
        *r = float64_set_sign(float64_infinity, s->inf_sign);
        return true;
    }
    if (!s->finite) {
        bool sign = s->zeros == 2 ||
            (s->zeros == 3 &&
             get_float_rounding_mode(fs) == float_round_down);
        *r = float64_set_sign(float64_zero, sign);
        return true;
    }
    return false;
}

static float64 mm_sum_zero(float_status *fs)
{
    /* Finite terms that cancel exactly. */
    return float64_set_sign(float64_zero,
                            get_float_rounding_mode(fs) == float_round_down);
}

/*
 * The sum as a float64 rounded to odd, for accumulators of at most 32
 * bits: the conversion to the accumulator format is then the only
 * rounding and the only source of overflow, underflow and inexact.
 */
static float64 mm_sum_to_f64_rto(MMSum *s, float_status *fs)
{
    float_status exact = *fs;
    uint64_t mant;
    float64 r;
    bool sign;
    int exp;

    if (mm_sum_special(s, fs, &r)) {
        return r;
    }
    if (!mm_sum_reduce(s, 53, &sign, &mant, &exp)) {
        return mm_sum_zero(fs);
    }
    r = float64_scalbn(uint64_to_float64(mant, &exact), exp, &exact);
    return float64_set_sign(r, sign);
}

/* The sum rounded to float64 with frm; float128 holds the sticky bit. */
static float64 mm_sum_to_f64(MMSum *s, float_status *fs)
{
    float_status exact = *fs;
    uint64_t mant;
    float128 wide;
    float64 r;
    bool sign;
    int exp;

    if (mm_sum_special(s, fs, &r)) {
        return r;
    }
    if (!mm_sum_reduce(s, 64, &sign, &mant, &exp)) {
        return mm_sum_zero(fs);
    }
    wide = float128_scalbn(uint64_to_float128(mant, &exact), exp, &exact);
    return float128_to_float64(sign ? float128_chs(wide) : wide, fs);
}

/* mm_acc_FMT: add the C element to the sum and round the total with frm. */
#define GEN_MM_ACC(FMT, T)                                              \
static T mm_acc_##FMT(MMSum *s, T acc, float_status *fs)                \
{                                                                       \
    mm_sum_add(s, mm_in_##FMT(acc, fs), fs);                            \
    return mm_out_##FMT(mm_sum_to_f64_rto(s, fs), fs);                  \
}

GEN_MM_ACC(e4m3, uint8_t)
GEN_MM_ACC(e5m2, uint8_t)
GEN_MM_ACC(f16,  uint16_t)
GEN_MM_ACC(bf16, uint16_t)
GEN_MM_ACC(f32,  uint32_t)

static uint64_t mm_acc_f64(MMSum *s, uint64_t acc, float_status *fs)
{
    mm_sum_add(s, mm_in_f64(acc, fs), fs);
    return mm_sum_to_f64(s, fs);
}

/*
 * mx_acc_int_FMT: integer inputs.  The exact block sum times 2^exp is
 * rounded to the accumulator format with frm, then added to acc with frm.
 * A block sum has at most 36 significant bits, so float64 holds the
 * scaled sum exactly.
 */
#define GEN_MX_ACC_INT(FMT, T, ADD)                                     \
static T mx_acc_int_##FMT(T acc, int64_t ip, int exp, float_status *fs) \
{                                                                       \
    float64 p = int64_to_float64_scalbn(ip, exp, fs);                   \
    return ADD(acc, mm_out_##FMT(p, fs), fs);                           \
}

GEN_MX_ACC_INT(f16,  uint16_t, float16_add)
GEN_MX_ACC_INT(bf16, uint16_t, bfloat16_add)
GEN_MX_ACC_INT(f32,  uint32_t, float32_add)
GEN_MX_ACC_INT(f64,  uint64_t, float64_add)

/* Floating-point multiply-accumulate, vm=1: the formats of A, B and C */
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3, OP_UUU_B, e4m3, e4m3, e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2, OP_UUU_B, e5m2, e5m2, e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2_from_e4m3, OP_UUU_B, e4m3, e4m3,
        e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3_from_e5m2, OP_UUU_B, e5m2, e5m2,
        e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f16, OP_UUU_H, f16, f16, f16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_bf16, OP_UUU_H, bf16, bf16, bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f32, OP_UUU_W, f32, f32, f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f64, OP_UUU_D, f64, f64, f64);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3_e4m3_e5m2, OP_UUU_B, e4m3, e5m2,
        e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2_e4m3_e5m2, OP_UUU_B, e4m3, e5m2,
        e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e4m3_e5m2_e4m3, OP_UUU_B, e5m2, e4m3,
        e4m3);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_e5m2_e5m2_e4m3, OP_UUU_B, e5m2, e4m3,
        e5m2);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f16_f16_bf16, OP_UUU_H, f16, bf16,
        f16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_bf16_f16_bf16, OP_UUU_H, f16, bf16,
        bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_f16_bf16_f16, OP_UUU_H, bf16, f16,
        f16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfmmacc_vv_bf16_bf16_f16, OP_UUU_H, bf16, f16,
        bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e4m3, WOP_UUU_B, e4m3, e4m3, f16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e5m2, WOP_UUU_B, e5m2, e5m2, f16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e4m3, WOP_UUU_B, e4m3, e4m3,
        bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e5m2, WOP_UUU_B, e5m2, e5m2,
        bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_f16, WOP_UUU_H, f16, f16, f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_bf16, WOP_UUU_H, bf16, bf16, f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f64_f32, WOP_UUU_W, f32, f32, f64);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e4m3_e5m2, WOP_UUU_B, e4m3, e5m2,
        f16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f16_e5m2_e4m3, WOP_UUU_B, e5m2, e4m3,
        f16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e4m3_e5m2, WOP_UUU_B, e4m3,
        e5m2, bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_bf16_e5m2_e4m3, WOP_UUU_B, e5m2,
        e4m3, bf16);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_f16_bf16, WOP_UUU_H, f16, bf16,
        f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfwmmacc_vv_f32_bf16_f16, WOP_UUU_H, bf16, f16,
        f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e4m3, QWOP_UUU_B, e4m3, e4m3,
        f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e5m2, QWOP_UUU_B, e5m2, e5m2,
        f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_f16, QWOP_UUU_H, f16, f16, f64);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_bf16, QWOP_UUU_H, bf16, bf16,
        f64);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e4m3_e5m2, QWOP_UUU_B, e4m3,
        e5m2, f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f32_e5m2_e4m3, QWOP_UUU_B, e5m2,
        e4m3, f32);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_f16_bf16, QWOP_UUU_H, f16, bf16,
        f64);
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vfqmmacc_vv_f64_bf16_f16, QWOP_UUU_H, bf16, f16,
        f64);

/* FP4 widening: 4-bit FP -> 8-bit FP accumulate */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfwmmacc_vv_e4m3_e2m1, uint8_t, uint32_t,
        uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfwmmacc_vv_e5m2_e2m1, uint8_t, uint32_t,
        uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1, e5m2)

/* FP4 quad-widening: 4-bit FP -> 16-bit FP accumulate */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfqmmacc_vv_f16_e2m1, uint16_t, uint32_t,
        uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vfqmmacc_vv_bf16_e2m1, uint16_t, uint32_t,
        uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1, bf16)

/* Octet-widening (W=8) FP4 E2M1 → FP32 */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_4BIT, vf8wmmacc_vv_f32_e2m1, uint32_t, uint32_t,
        uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1, f32)

/* Octet-widening (W=8) FP8 → FP64 */
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e4m3, O8WOP_UUU_D, e4m3, e4m3,
        f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e5m2, O8WOP_UUU_D, e5m2, e5m2,
        f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e4m3_e5m2, O8WOP_UUU_D, e4m3,
        e5m2, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV, vf8wmmacc_vv_f64_e5m2_e4m3, O8WOP_UUU_D, e5m2,
        e4m3, f64)

/* ── Microscaling (MX) variants: vm=0, scale from v0 ────────────────────── */

/* vfmmacc MX same-width */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_mx, uint8_t, uint8_t, uint8_t,
        uint8_t, uint8_t, e4m3, e4m3, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_mx, uint8_t, uint8_t, uint8_t,
        uint8_t, uint8_t, e5m2, e5m2, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_from_e4m3_mx, uint8_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e4m3, e4m3, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_from_e5m2_mx, uint8_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e5m2, e5m2, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_e4m3_e5m2_mx, uint8_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e4m3, e5m2, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_e4m3_e5m2_mx, uint8_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e4m3, e5m2, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e4m3_e5m2_e4m3_mx, uint8_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e5m2, e4m3, e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_e5m2_e5m2_e4m3_mx, uint8_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e5m2, e4m3, e5m2)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_mx, uint16_t, uint16_t,
        uint16_t, uint16_t, uint16_t, f16, f16, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_mx, uint16_t, uint16_t,
        uint16_t, uint16_t, uint16_t, bf16, bf16, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_f16_bf16_mx, uint16_t,
        uint16_t, uint16_t, uint16_t, uint16_t, f16, bf16, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_f16_bf16_mx, uint16_t,
        uint16_t, uint16_t, uint16_t, uint16_t, f16, bf16, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f16_bf16_f16_mx, uint16_t,
        uint16_t, uint16_t, uint16_t, uint16_t, bf16, f16, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_bf16_bf16_f16_mx, uint16_t,
        uint16_t, uint16_t, uint16_t, uint16_t, bf16, f16, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f32_mx, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t, f32, f32, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfmmacc_vv_f64_mx, uint64_t, uint64_t,
        uint64_t, uint64_t, uint64_t, f64, f64, f64)

/* vfwmmacc MX widening (byte-aligned inputs) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e4m3_mx, uint16_t, uint8_t,
        uint8_t, uint8_t, uint8_t, e4m3, e4m3, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e4m3_mx, uint16_t, uint8_t,
        uint8_t, uint8_t, uint8_t, e4m3, e4m3, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e5m2_mx, uint16_t, uint8_t,
        uint8_t, uint8_t, uint8_t, e5m2, e5m2, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e5m2_mx, uint16_t, uint8_t,
        uint8_t, uint8_t, uint8_t, e5m2, e5m2, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e4m3_e5m2_mx, uint16_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e4m3, e5m2, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e4m3_e5m2_mx, uint16_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e4m3, e5m2, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f16_e5m2_e4m3_mx, uint16_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e5m2, e4m3, f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_bf16_e5m2_e4m3_mx, uint16_t,
        uint8_t, uint8_t, uint8_t, uint8_t, e5m2, e4m3, bf16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_f16_mx, uint32_t, uint16_t,
        uint16_t, uint16_t, uint16_t, f16, f16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_bf16_mx, uint32_t, uint16_t,
        uint16_t, uint16_t, uint16_t, bf16, bf16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_f16_bf16_mx, uint32_t,
        uint16_t, uint16_t, uint16_t, uint16_t, f16, bf16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f32_bf16_f16_mx, uint32_t,
        uint16_t, uint16_t, uint16_t, uint16_t, bf16, f16, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfwmmacc_vv_f64_f32_mx, uint64_t, uint32_t,
        uint32_t, uint32_t, uint32_t, f32, f32, f64)

/* vfwmmacc MX 4-bit inputs (E2M1 only) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfwmmacc_vv_e4m3_e2m1_mx, uint8_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1,
        e4m3)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfwmmacc_vv_e5m2_e2m1_mx, uint8_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1,
        e5m2)

/* vfqmmacc MX quad-widening (byte-aligned inputs) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e4m3_mx, uint32_t, uint8_t,
        uint8_t, uint32_t, uint32_t, e4m3, e4m3, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e5m2_mx, uint32_t, uint8_t,
        uint8_t, uint32_t, uint32_t, e5m2, e5m2, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e4m3_e5m2_mx, uint32_t,
        uint8_t, uint8_t, uint32_t, uint32_t, e4m3, e5m2, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f32_e5m2_e4m3_mx, uint32_t,
        uint8_t, uint8_t, uint32_t, uint32_t, e5m2, e4m3, f32)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_f16_mx, uint64_t, uint16_t,
        uint16_t, uint64_t, uint64_t, f16, f16, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_bf16_mx, uint64_t, uint16_t,
        uint16_t, uint64_t, uint64_t, bf16, bf16, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_f16_bf16_mx, uint64_t,
        uint16_t, uint16_t, uint64_t, uint64_t, f16, bf16, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vfqmmacc_vv_f64_bf16_f16_mx, uint64_t,
        uint16_t, uint16_t, uint64_t, uint64_t, bf16, f16, f64)

/* vfqmmacc MX 4-bit inputs (E2M1 only) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfqmmacc_vv_f16_e2m1_mx, uint16_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1,
        f16)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vfqmmacc_vv_bf16_e2m1_mx, uint16_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1,
        bf16)

/* vf8wmmacc MX: E2M1+scale→FP32 (SEW=32, W=8, vm=0) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX_4BIT, vf8wmmacc_vv_f32_e2m1_mx, uint32_t,
        uint32_t, uint32_t, tile_extract_uint4, tile_extract_uint4, e2m1, e2m1,
        f32)

/* vf8wmmacc MX: OFP8+scale→FP64 (SEW=64, W=8, vm=0) */
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e4m3_mx, uint64_t, uint8_t,
        uint8_t, uint64_t, uint64_t, e4m3, e4m3, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e5m2_mx, uint64_t, uint8_t,
        uint8_t, uint64_t, uint64_t, e5m2, e5m2, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e4m3_e5m2_mx, uint64_t,
        uint8_t, uint8_t, uint64_t, uint64_t, e4m3, e5m2, f64)
RVVCALL(GEN_ZVVMM_VFMMACC_VV_MX, vf8wmmacc_vv_f64_e5m2_e4m3_mx, uint64_t,
        uint8_t, uint8_t, uint64_t, uint64_t, e5m2, e4m3, f64)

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
    tile_extract_int4, tile_extract_int4,
    f16)
GEN_ZVVMM_VFIMMACC_VV_4BIT(vfqimmacc_vv_bf16_ss, uint16_t, int32_t,
    tile_extract_int4, tile_extract_int4,
    bf16)
/* I8 → F32 (sew=2, widening=4) */
GEN_ZVVMM_VFIMMACC_VV(vfqimmacc_vv_f32_ss,  uint32_t, int8_t,  int8_t,  int64_t,
    f32)
/* I16 → F64 (sew=3, widening=4) */
GEN_ZVVMM_VFIMMACC_VV(vfqimmacc_vv_f64_ss,  uint64_t, int16_t, int16_t, int64_t,
    f64)

/* vf8wimmacc: signed integer inputs → FP accumulator, E8M0 MX (W=8) */
/* I4 nibble → F32 (sew=2, widening=8) */
GEN_ZVVMM_VFIMMACC_VV_4BIT(vf8wimmacc_vv_f32_ss, uint32_t, int32_t,
    tile_extract_int4, tile_extract_int4,
    f32)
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
