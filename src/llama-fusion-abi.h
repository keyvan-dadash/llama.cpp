#pragma once
// ABI 2 POD types from fusion-gen at bf488d674. Keep these declarations
// in sync with generated kernel.h; only the RISC-V adapter includes this.
#include <stddef.h>
#include <stdint.h>

struct FusionQ8 {
    int8_t qs[32];
    float scale;
};
static_assert(sizeof(FusionQ8) == 36, "Q8 layout");
static_assert(offsetof(FusionQ8, scale) == 32, "Q8 scale offset");
static_assert(sizeof(_Float16) == 2, "FP16 ABI");

struct FusionArgs {
    int ntokens;
    int history;
    int kv_capacity;
    const FusionQ8 * x;
    const void * wq;
    const void * wo;
    const float * q_bias;
    const float * q_norm;
    int q_norm_stride;
    float norm_eps;
    int rope_mode;
    const float * cos;
    const float * sin;
    const _Float16 * k;
    const _Float16 * v;
    const float * mask;
    float attention_scale;
    float * partial_y;
};
