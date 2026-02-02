#ifndef RVV_MACROS_H
#define RVV_MACROS_H

#include <riscv_vector.h>

/*
 * C-compatible macro wrappers for RISC-V Vector intrinsics
 * Naming convention: OPERATION_TYPE_LMUL
 * Example: VECTOR_LOAD_F32M1, VECTOR_MAX_VV_F32M1
 */

/* ==================== SET VECTOR LENGTH ==================== */

/* Set vector length */
#define SET_VL_E32M1(avl)       __riscv_vsetvl_e32m1(avl)
#define SET_VL_E32M2(avl)       __riscv_vsetvl_e32m2(avl)
#define SET_VL_E32M4(avl)       __riscv_vsetvl_e32m4(avl)
#define SET_VL_E32M8(avl)       __riscv_vsetvl_e32m8(avl)

/* Set vector length max */
#define SET_VL_MAX_E32M1()      __riscv_vsetvlmax_e32m1()
#define SET_VL_MAX_E32M2()      __riscv_vsetvlmax_e32m2()
#define SET_VL_MAX_E32M4()      __riscv_vsetvlmax_e32m4()
#define SET_VL_MAX_E32M8()      __riscv_vsetvlmax_e32m8()

/* ==================== VECTOR LOAD ==================== */

/* Float32 load */
#define VECTOR_LOAD_F32M1(base, vl)     __riscv_vle32_v_f32m1(base, vl)
#define VECTOR_LOAD_F32M2(base, vl)     __riscv_vle32_v_f32m2(base, vl)
#define VECTOR_LOAD_F32M4(base, vl)     __riscv_vle32_v_f32m4(base, vl)
#define VECTOR_LOAD_F32M8(base, vl)     __riscv_vle32_v_f32m8(base, vl)

/* ==================== VECTOR STORE ==================== */

/* Float32 store */
#define VECTOR_STORE_F32M1(base, val, vl)   __riscv_vse32_v_f32m1(base, val, vl)
#define VECTOR_STORE_F32M2(base, val, vl)   __riscv_vse32_v_f32m2(base, val, vl)
#define VECTOR_STORE_F32M4(base, val, vl)   __riscv_vse32_v_f32m4(base, val, vl)
#define VECTOR_STORE_F32M8(base, val, vl)   __riscv_vse32_v_f32m8(base, val, vl)

/* Uint32 store */
#define VECTOR_STORE_U32M1(base, val, vl)   __riscv_vse32_v_u32m1(base, val, vl)
#define VECTOR_STORE_U32M2(base, val, vl)   __riscv_vse32_v_u32m2(base, val, vl)
#define VECTOR_STORE_U32M4(base, val, vl)   __riscv_vse32_v_u32m4(base, val, vl)
#define VECTOR_STORE_U32M8(base, val, vl)   __riscv_vse32_v_u32m8(base, val, vl)

/* ==================== VECTOR ARITHMETIC ==================== */

/* Vector-Vector Subtraction */
#define VECTOR_SUB_VV_F32M1(op1, op2, vl)   __riscv_vfsub_vv_f32m1(op1, op2, vl)
#define VECTOR_SUB_VV_F32M2(op1, op2, vl)   __riscv_vfsub_vv_f32m2(op1, op2, vl)
#define VECTOR_SUB_VV_F32M4(op1, op2, vl)   __riscv_vfsub_vv_f32m4(op1, op2, vl)
#define VECTOR_SUB_VV_F32M8(op1, op2, vl)   __riscv_vfsub_vv_f32m8(op1, op2, vl)

/* ==================== VECTOR MIN/MAX ==================== */

/* Vector-Vector Max (float) */
#define VECTOR_MAX_VV_F32M1(op1, op2, vl)   __riscv_vfmax_vv_f32m1(op1, op2, vl)
#define VECTOR_MAX_VV_F32M2(op1, op2, vl)   __riscv_vfmax_vv_f32m2(op1, op2, vl)
#define VECTOR_MAX_VV_F32M4(op1, op2, vl)   __riscv_vfmax_vv_f32m4(op1, op2, vl)
#define VECTOR_MAX_VV_F32M8(op1, op2, vl)   __riscv_vfmax_vv_f32m8(op1, op2, vl)

/* Vector-Scalar Max (float) */
#define VECTOR_MAX_VF_F32M1(op1, op2, vl)   __riscv_vfmax_vf_f32m1(op1, op2, vl)
#define VECTOR_MAX_VF_F32M2(op1, op2, vl)   __riscv_vfmax_vf_f32m2(op1, op2, vl)
#define VECTOR_MAX_VF_F32M4(op1, op2, vl)   __riscv_vfmax_vf_f32m4(op1, op2, vl)
#define VECTOR_MAX_VF_F32M8(op1, op2, vl)   __riscv_vfmax_vf_f32m8(op1, op2, vl)

/* Vector-Vector Min (float) */
#define VECTOR_MIN_VV_F32M1(op1, op2, vl)   __riscv_vfmin_vv_f32m1(op1, op2, vl)
#define VECTOR_MIN_VV_F32M2(op1, op2, vl)   __riscv_vfmin_vv_f32m2(op1, op2, vl)
#define VECTOR_MIN_VV_F32M4(op1, op2, vl)   __riscv_vfmin_vv_f32m4(op1, op2, vl)
#define VECTOR_MIN_VV_F32M8(op1, op2, vl)   __riscv_vfmin_vv_f32m8(op1, op2, vl)

/* ==================== VECTOR MOVE ==================== */

/* Scalar to Vector broadcast (float) */
#define VECTOR_MOVE_F32M1(scalar, vl)       __riscv_vfmv_v_f_f32m1(scalar, vl)
#define VECTOR_MOVE_F32M2(scalar, vl)       __riscv_vfmv_v_f_f32m2(scalar, vl)
#define VECTOR_MOVE_F32M4(scalar, vl)       __riscv_vfmv_v_f_f32m4(scalar, vl)
#define VECTOR_MOVE_F32M8(scalar, vl)       __riscv_vfmv_v_f_f32m8(scalar, vl)

/* Extract first element to scalar (float) */
#define VECTOR_EXTRACT_F32M1(vec)           __riscv_vfmv_f_s_f32m1_f32(vec)
#define VECTOR_EXTRACT_F32M2(vec)           __riscv_vfmv_f_s_f32m2_f32(vec)
#define VECTOR_EXTRACT_F32M4(vec)           __riscv_vfmv_f_s_f32m4_f32(vec)
#define VECTOR_EXTRACT_F32M8(vec)           __riscv_vfmv_f_s_f32m8_f32(vec)

/* ==================== VECTOR SLIDEDOWN ==================== */

/* Slide down (float) */
#define VECTOR_SLIDEDOWN_F32M1(src, offset, vl)   __riscv_vslidedown_vx_f32m1(src, offset, vl)
#define VECTOR_SLIDEDOWN_F32M2(src, offset, vl)   __riscv_vslidedown_vx_f32m2(src, offset, vl)
#define VECTOR_SLIDEDOWN_F32M4(src, offset, vl)   __riscv_vslidedown_vx_f32m4(src, offset, vl)
#define VECTOR_SLIDEDOWN_F32M8(src, offset, vl)   __riscv_vslidedown_vx_f32m8(src, offset, vl)

/* ==================== VECTOR COMPARISON ==================== */

/* Greater than or equal (float) - Vector-Vector */
#define VECTOR_GE_VV_F32M1(op1, op2, vl)    __riscv_vmfge_vv_f32m1_b32(op1, op2, vl)
#define VECTOR_GE_VV_F32M2(op1, op2, vl)    __riscv_vmfge_vv_f32m2_b16(op1, op2, vl)
#define VECTOR_GE_VV_F32M4(op1, op2, vl)    __riscv_vmfge_vv_f32m4_b8(op1, op2, vl)
#define VECTOR_GE_VV_F32M8(op1, op2, vl)    __riscv_vmfge_vv_f32m8_b4(op1, op2, vl)

/* ==================== VECTOR COUNT POP ==================== */

/* Count population of mask */
#define VECTOR_CPOP_B32(mask, vl)           __riscv_vcpop_m_b32(mask, vl)
#define VECTOR_CPOP_B16(mask, vl)           __riscv_vcpop_m_b16(mask, vl)
#define VECTOR_CPOP_B8(mask, vl)            __riscv_vcpop_m_b8(mask, vl)
#define VECTOR_CPOP_B4(mask, vl)            __riscv_vcpop_m_b4(mask, vl)

/* ==================== VECTOR INDEX ==================== */

/* Generate vector of indices (uint32) */
#define VECTOR_VID_U32M1(vl)                __riscv_vid_v_u32m1(vl)
#define VECTOR_VID_U32M2(vl)                __riscv_vid_v_u32m2(vl)
#define VECTOR_VID_U32M4(vl)                __riscv_vid_v_u32m4(vl)
#define VECTOR_VID_U32M8(vl)                __riscv_vid_v_u32m8(vl)

/* ==================== VECTOR COMPRESS ==================== */

/* Compress (uint32) */
#define VECTOR_COMPRESS_U32M1(src, mask, vl)    __riscv_vcompress_vm_u32m1(src, mask, vl)
#define VECTOR_COMPRESS_U32M2(src, mask, vl)    __riscv_vcompress_vm_u32m2(src, mask, vl)
#define VECTOR_COMPRESS_U32M4(src, mask, vl)    __riscv_vcompress_vm_u32m4(src, mask, vl)
#define VECTOR_COMPRESS_U32M8(src, mask, vl)    __riscv_vcompress_vm_u32m8(src, mask, vl)

#endif /* RVV_MACROS_H */
