// Prefill-only four-token W_O, with the original 256-output packed ABI.
// Included inside the fused1024 namespace under the standard RVV guard.
// Each 64-byte load contains weights for two sets of 64 outputs:
//   low  -> half + [0, 63]
//   high -> half + 128 + [0, 63]
// half is 0 or 64. Two calls cover all 256 outputs, without repacking.
// One FP32 sum per token/output stays live across all 12 input blocks.
static __attribute__((noinline)) void prefill_wo_four_half(
        const uint8_t * panel,
        const int8_t (* const x[4])[Q4_BLOCK_SIZE],
        const float * const xs[4], float * const y[4], size_t half) {
    constexpr size_t VL4 = 64;
    constexpr size_t HI = WO_SUBTILE_OUTPUTS / 2;
    static_assert(HI == 2 * VL4, "WO4 assumes the existing 256-output ABI");
    GGML_ASSERT(half == 0 || half == VL4);

    const auto zero = __riscv_vfmv_v_f_f32m2(0.0f, VL4);
    vfloat32m2_t a0lo = zero, a0hi = zero;
    vfloat32m2_t a1lo = zero, a1hi = zero;
    vfloat32m2_t a2lo = zero, a2hi = zero;
    vfloat32m2_t a3lo = zero, a3hi = zero;

    const auto add_block = [&](vfloat32m2_t & dst, vint16m1_t sum,
                               vfloat32m2_t ws, float scale) {
        // Same multiplication order and block accumulation as WO2.
        dst = __riscv_vfadd_vv_f32m2(dst,
            __riscv_vfmul_vf_f32m2(
                __riscv_vfmul_vv_f32m2(
                    __riscv_vfwcvt_f_x_v_f32m2(sum, VL4), ws, VL4),
                scale, VL4), VL4);
    };

    for (int b = 0; b < WO_BLOCKS_PER_Q_GROUP; ++b) {
        const uint8_t * block = panel + b * WO_BLOCK_BYTES;
        vint16m1_t s0lo = __riscv_vmv_v_x_i16m1(0, VL4);
        vint16m1_t s0hi = __riscv_vmv_v_x_i16m1(0, VL4);
        vint16m1_t s1lo = __riscv_vmv_v_x_i16m1(0, VL4);
        vint16m1_t s1hi = __riscv_vmv_v_x_i16m1(0, VL4);
        vint16m1_t s2lo = __riscv_vmv_v_x_i16m1(0, VL4);
        vint16m1_t s2hi = __riscv_vmv_v_x_i16m1(0, VL4);
        vint16m1_t s3lo = __riscv_vmv_v_x_i16m1(0, VL4);
        vint16m1_t s3hi = __riscv_vmv_v_x_i16m1(0, VL4);

        // A single packed load supplies all eight widening MACs. With Q8
        // clamped to [-127,127], 32 Q4 x Q8 products fit in signed INT16.
        for (int k = 0; k < Q4_BLOCK_SIZE; ++k) {
            const auto packed = __riscv_vle8_v_u8mf2(
                block + k * WO_COL_BYTES + half, VL4);
            const auto lo8 = __riscv_vreinterpret_v_u8mf2_i8mf2(
                __riscv_vsub_vx_u8mf2(__riscv_vand_vx_u8mf2(packed, 15, VL4), 8, VL4));
            const auto hi8 = __riscv_vreinterpret_v_u8mf2_i8mf2(
                __riscv_vsub_vx_u8mf2(__riscv_vsrl_vx_u8mf2(packed, 4, VL4), 8, VL4));
            const int8_t x0 = x[0][b][k];
            s0lo = __riscv_vwmacc_vx_i16m1(s0lo, x0, lo8, VL4);
            s0hi = __riscv_vwmacc_vx_i16m1(s0hi, x0, hi8, VL4);
            const int8_t x1 = x[1][b][k];
            s1lo = __riscv_vwmacc_vx_i16m1(s1lo, x1, lo8, VL4);
            s1hi = __riscv_vwmacc_vx_i16m1(s1hi, x1, hi8, VL4);
            const int8_t x2 = x[2][b][k];
            s2lo = __riscv_vwmacc_vx_i16m1(s2lo, x2, lo8, VL4);
            s2hi = __riscv_vwmacc_vx_i16m1(s2hi, x2, hi8, VL4);
            const int8_t x3 = x[3][b][k];
            s3lo = __riscv_vwmacc_vx_i16m1(s3lo, x3, lo8, VL4);
            s3hi = __riscv_vwmacc_vx_i16m1(s3hi, x3, hi8, VL4);
        }

        const float * scales = reinterpret_cast<const float *>(block + Q4_BLOCK_SIZE * WO_COL_BYTES);
        // Consume low sums first; their registers can be reused by high scales.
        {
            const auto ws = __riscv_vle32_v_f32m2(scales + half, VL4);
            add_block(a0lo, s0lo, ws, xs[0][b]);
            add_block(a1lo, s1lo, ws, xs[1][b]);
            add_block(a2lo, s2lo, ws, xs[2][b]);
            add_block(a3lo, s3lo, ws, xs[3][b]);
        }
        {
            const auto ws = __riscv_vle32_v_f32m2(scales + HI + half, VL4);
            add_block(a0hi, s0hi, ws, xs[0][b]);
            add_block(a1hi, s1hi, ws, xs[1][b]);
            add_block(a2hi, s2hi, ws, xs[2][b]);
            add_block(a3hi, s3hi, ws, xs[3][b]);
        }
    }

    // Outputs are written once per half; both halves are disjoint.
    __riscv_vse32_v_f32m2(y[0] + half, a0lo, VL4);
    __riscv_vse32_v_f32m2(y[0] + HI + half, a0hi, VL4);
    __riscv_vse32_v_f32m2(y[1] + half, a1lo, VL4);
    __riscv_vse32_v_f32m2(y[1] + HI + half, a1hi, VL4);
    __riscv_vse32_v_f32m2(y[2] + half, a2lo, VL4);
    __riscv_vse32_v_f32m2(y[2] + HI + half, a2hi, VL4);
    __riscv_vse32_v_f32m2(y[3] + half, a3lo, VL4);
    __riscv_vse32_v_f32m2(y[3] + HI + half, a3hi, VL4);
}
