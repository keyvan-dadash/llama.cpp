#pragma once

#include <cstddef>
#include <cstdint>

// Pack one already-rounded FP16 key row at its actual cache slot.
// Row: [head][dimension]. Columns: [head][block][dimension][lane].
// All dimensions are positive and slot < capacity, checked by the caller.
// The use of uint16_t preserves the exact bits in the original GGML cache.
inline void llama_fusion_pack_k_slot(std::uint16_t * columns, const std::uint16_t * row,
        std::size_t slot, std::size_t kcol, std::size_t dq, std::size_t hkv, std::size_t blocks) {
    const std::size_t block = slot / kcol;
    const std::size_t lane  = slot % kcol;
    for (std::size_t h = 0; h < hkv; ++h) {
        auto * dst = columns + ((h*blocks + block)*dq)*kcol + lane;
        const auto * src = row + h*dq;
        for (std::size_t d = 0; d < dq; ++d) {
            dst[d*kcol] = src[d];
        }
    }
}
