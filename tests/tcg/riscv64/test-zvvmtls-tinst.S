/*
 * RISC-V Zvvmtls: trap values of the tile loads and stores
 *
 * A faulting tile transfer is a vector access, which has no transformed
 * instruction: mtinst must be 0.  Scalar fld/fsd keep a nonzero mtinst.
 * A tile transfer with an illegal VL reports its encoding in mtval.
 *
 * The exit code is the number of the first failing case, 0 on success.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

	.option	norvc

#define CSR_MTINST		0x34a

#define CAUSE_ILLEGAL_INST	2
#define CAUSE_LOAD_ACCESS	5
#define CAUSE_STORE_ACCESS	7

#define MSTATUS_VS_FS		0x2600	/* VS = FS = Initial */

/* SEW=32, LMUL=1, lambda=2 */
#define VTYPE_E32_M1_L2		((2 << 3) | (2 << 60))

#define UNMAPPED_ADDR		0x10

/* v8, (a0), a1, unmasked, lambda from vtype */
#define INSN_VMTL		0x12b57407
#define INSN_VMTTL		0x16b57407
#define INSN_VMTS		0x12b57427

/* f0, 0(a0) and their transformed forms (rs1 cleared) */
#define INSN_FLD		0x00053007
#define TINST_FLD		0x00003007
#define INSN_FSD		0x00053027
#define TINST_FSD		0x00003027

/* Run insn, then compare mcause, mtval and mtinst of its trap. */
.macro	check num, insn, cause, tval, tinst
	li	a2, \num
	li	s0, -1
	.word	\insn
	li	t0, \cause
	bne	s0, t0, fail
	li	t0, \tval
	bne	s1, t0, fail
	li	t0, \tinst
	bne	s2, t0, fail
.endm

	.text
	.global _start
_start:
	lla	t0, trap
	csrw	mtvec, t0
	li	t0, MSTATUS_VS_FS
	csrs	mstatus, t0

	li	a0, UNMAPPED_ADDR
	li	a1, 2			/* leading dimension */
	li	t1, VTYPE_E32_M1_L2
	li	t0, 4			/* VL */
	vsetvl	zero, t0, t1

	check	1, INSN_VMTL,  CAUSE_LOAD_ACCESS,  UNMAPPED_ADDR, 0
	check	2, INSN_VMTTL, CAUSE_LOAD_ACCESS,  UNMAPPED_ADDR, 0
	check	3, INSN_VMTS,  CAUSE_STORE_ACCESS, UNMAPPED_ADDR, 0
	check	4, INSN_FLD,   CAUSE_LOAD_ACCESS,  UNMAPPED_ADDR, TINST_FLD
	check	5, INSN_FSD,   CAUSE_STORE_ACCESS, UNMAPPED_ADDR, TINST_FSD

	/* VL = 3 is not a multiple of lambda * LMUL */
	li	t0, 3
	vsetvl	zero, t0, t1
	check	6, INSN_VMTL, CAUSE_ILLEGAL_INST, INSN_VMTL, 0

	li	a2, 0

/* Exit with semihosting, code in a2 */
fail:
	lla	a1, semiargs
	li	t0, 0x20026	/* ADP_Stopped_ApplicationExit */
	sd	t0, 0(a1)
	sd	a2, 8(a1)
	li	a0, 0x20	/* TARGET_SYS_EXIT_EXTENDED */

	/* Semihosting call sequence */
	.balign	16
	slli	zero, zero, 0x1f
	ebreak
	srai	zero, zero, 0x7
	j	.

/* Save the trap values in s0-s2 and skip the faulting instruction */
	.balign	4
trap:
	csrr	s0, mcause
	csrr	s1, mtval
	csrr	s2, CSR_MTINST
	csrr	t0, mepc
	addi	t0, t0, 4
	csrw	mepc, t0
	mret

	.data
	.balign	8
semiargs:
	.space	16
