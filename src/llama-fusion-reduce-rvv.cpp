#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

namespace {
// Vectorize over output features, never across the reduction dimension.
// Fixed counts let the compiler unroll the common four/eight-worker cases.
// Keep the original ascending worker order and FP32 accumulation.
template<int Fixed, bool AddResidual = false>
void reduce_span_rvv(const float * const * src, int active, float * dst, int64_t n,
                     const float * residual = nullptr) {
    for (int64_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(n - i));
        auto sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int w = 0; w < (Fixed ? Fixed : active); ++w) {
            const auto v = __riscv_vle32_v_f32m4(src[w] + i, vl);
            sum = __riscv_vfadd_vv_f32m4(sum, v, vl);
        }
        if constexpr (AddResidual) {
            const auto x = __riscv_vle32_v_f32m4(residual + i, vl);
            sum = __riscv_vfadd_vv_f32m4(sum, x, vl);
        }
        __riscv_vse32_v_f32m4(dst + i, sum, vl);
        i += vl;
    }
}
} // namespace

void llama_fusion_reduce_rvv(const float * const * src, int active, float * dst, int64_t n) {
    switch (active) {
        case 4: reduce_span_rvv<4>(src, active, dst, n); break;
        case 8: reduce_span_rvv<8>(src, active, dst, n); break;
        default: reduce_span_rvv<0>(src, active, dst, n); break;
    }
}

// Add the original residual only after the ascending worker sum.
void llama_fusion_reduce_residual_rvv(const float * const * src, int active, float * dst,
                                      int64_t n, const float * residual) {
    switch (active) {
        case 4: reduce_span_rvv<4, true>(src, active, dst, n, residual); break;
        case 8: reduce_span_rvv<8, true>(src, active, dst, n, residual); break;
        default: reduce_span_rvv<0, true>(src, active, dst, n, residual); break;
    }
}
