#include "../src/llama-fusion-kv.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

// Test the exact helper used by the cache-write callback, independently of
// model loading and attention. Keep checks active in Release/NDEBUG builds.
static void test_layout(size_t dq, size_t hkv, size_t kcol) {
    const size_t capacity = 2*kcol + 5; // a deliberately padded last block
    const size_t blocks = (capacity + kcol - 1)/kcol;
    constexpr uint16_t untouched = 0xa53c;
    std::vector<uint16_t> normal(capacity*hkv*dq, untouched);
    std::vector<uint16_t> columns(hkv*blocks*dq*kcol, untouched);

    auto write = [&](size_t slot, size_t epoch) {
        auto * row = normal.data() + slot*hkv*dq;
        for (size_t h = 0; h < hkv; ++h) {
            for (size_t d = 0; d < dq; ++d) {
                row[h*dq+d] = uint16_t(slot*29 + h*353 + d*17 + epoch*1999);
            }
        }
        // FP16 negative zero, subnormal, NaN payload, largest finite value.
        row[0] = 0x8000;
        row[1] = 0x0001;
        row[2] = 0x7e01;
        row[3] = 0x7bff;
        llama_fusion_pack_k_slot(columns.data(), row, slot, kcol, dq, hkv, blocks);
    };

    auto check = [&]() {
        // Independent oracle walks the complete physical layout in order,
        // including unfilled cache slots and padding beyond capacity.
        size_t i = 0;
        for (size_t h = 0; h < hkv; ++h) {
            for (size_t b = 0; b < blocks; ++b) {
                for (size_t d = 0; d < dq; ++d) {
                    for (size_t l = 0; l < kcol; ++l, ++i) {
                        const size_t slot = b*kcol+l;
                        const uint16_t want = slot < capacity ? normal[(slot*hkv+h)*dq+d] : untouched;
                        if (columns[i] != want) {
                            std::fprintf(stderr, "Fusion K mismatch: Dq=%zu Hkv=%zu KCOL=%zu h=%zu b=%zu d=%zu lane=%zu\n",
                                    dq, hkv, kcol, h, b, d, l);
                            std::abort();
                        }
                    }
                }
            }
        }
    };

    // Nonconsecutive slot writes, crossing block boundaries, then overwrite.
    for (const size_t slot : {capacity-1, kcol, kcol-1, size_t(0)}) {
        write(slot, 1);
        check();
    }
    write(kcol, 2);
    check();
    // Fill every slot in reverse order, then overwrite only one again.
    for (size_t s = capacity; s > 0; --s) {
        write(s-1, 3);
    }
    check();
    write(capacity-1, 4);
    check();
}

int main() {
    size_t cases = 0;
    // Covers the head dimensions/head counts of the planned model set and
    // the selected history tiles, without requiring any GGUF files.
    for (const size_t dq : {64, 128, 256}) {
        for (const size_t hkv : {1, 2, 4, 5, 8}) {
            for (const size_t kcol : {32, 64, 128}) {
                test_layout(dq, hkv, kcol);
                ++cases;
            }
        }
    }
    std::printf("Fusion K layout: %zu cases passed\n", cases);
    return 0;
}
