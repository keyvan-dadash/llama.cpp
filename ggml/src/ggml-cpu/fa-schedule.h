#pragma once

// Opt-in standalone FlashAttention loop-order experiment. Shared by the
// C workspace planner and C++ kernel so their scratch strides agree.
#include "common.h"
#include <stdlib.h>
#include <string.h>

static inline int ggml_fa_schedule_mode(void) {
    const char * mode = getenv("GGML_FA_SCHEDULE");
    if (mode && strcmp(mode, "query") == 0)   return 1;
    if (mode && strcmp(mode, "history") == 0) return 2;
    if (mode && strcmp(mode, "generated") == 0) return 3;
    return 0;
}

// Deliberately target K3: four adjacent workers per computing group. Whole
// KV heads per CG, balanced contiguous query-head ranges inside each CG.
static inline void ggml_fa_schedule_heads(int64_t H, int64_t G, int nth, int ith,
        int64_t * first, int64_t * last) {
    const int cgs = nth/4, cg = ith/4, cu = ith%4;
    const int64_t kv_base = (G/cgs)*cg + (cg < G%cgs ? cg : G%cgs);
    const int64_t nk = G/cgs + (cg < G%cgs);
    const int64_t h = H/G, nh = nk*h;
    *first = kv_base*h + (nh/4)*cu + (cu < nh%4 ? cu : nh%4);
    *last = *first + nh/4 + (cu < nh%4);
}

static inline int ggml_fa_schedule_supported(const struct ggml_tensor * dst, int nth) {
    const struct ggml_tensor * q = dst->src[0];
    const struct ggml_tensor * k = dst->src[1];
    const struct ggml_tensor * v = dst->src[2];
    const struct ggml_tensor * mask = dst->src[3];
    const struct ggml_tensor * rows = dst->src[5];
    float bias, softcap;
    memcpy(&bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));
    return (nth == 4 || nth == 8) && q->ne[1] >= GGML_FA_TILE_Q && q->ne[1] <= 256 &&
        q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
        q->ne[0] == k->ne[0] && k->ne[2] >= nth/4 && k->ne[2] == v->ne[2] &&
        k->ne[1] == v->ne[1] && q->ne[2] % k->ne[2] == 0 &&
        dst->ne[0] == v->ne[0] && dst->ne[1] == q->ne[2] && dst->ne[2] == q->ne[1] &&
        dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float) &&
        q->nb[0] == sizeof(float) && k->nb[0] == sizeof(ggml_fp16_t) && v->nb[0] == sizeof(ggml_fp16_t) &&
        (!mask || (mask->type == GGML_TYPE_F16 && mask->nb[0] == sizeof(ggml_fp16_t) && mask->ne[1] >= q->ne[1])) &&
        (!rows || (rows->type == GGML_TYPE_I32 && rows->nb[0] == sizeof(int32_t))) &&
        !dst->src[4] && bias == 0.0f && softcap == 0.0f;
}

// Maximum rows for one local KV group, not every query head in the model.
// A common per-thread stride makes the workspace independent of execution order.
static inline size_t ggml_fa_schedule_rows(const struct ggml_tensor * dst, int nth) {
    const int64_t H = dst->src[0]->ne[2], G = dst->src[1]->ne[2];
    const int64_t hs = H/G;
    int64_t max_heads = 0;
    for (int i = 0; i < nth; ++i) {
        int64_t first, last;
        ggml_fa_schedule_heads(H, G, nth, i, &first, &last);
        for (int64_t h = first; h < last;) {
            const int64_t boundary = (h/hs+1)*hs;
            const int64_t end = last < boundary ? last : boundary;
            if (end-h > max_heads) max_heads = end-h;
            h = end;
        }
    }
    return (size_t) max_heads * dst->src[0]->ne[1];
}

static inline size_t ggml_fa_schedule_stride(const struct ggml_tensor * dst, int nth) {
    const size_t DK = dst->src[1]->ne[0], DV = dst->src[2]->ne[0];
    const size_t rows = ggml_fa_schedule_rows(dst, nth);
    const size_t floats = rows*(DK+DV+2) + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_KV*(DK+DV);
    return ((floats*sizeof(float)+63)/64)*64;
}

// Fixed Llama-3.2-1B / RVV1024 standalone generated FA experiment.
// A single stream, 64 queries, 32 Q heads / 8 KV heads, Dq=Dv=64.
static inline int ggml_fa_generated_supported(const struct ggml_tensor * dst, int nth) {
    if (!ggml_fa_schedule_supported(dst, nth)) {
        return 0;
    }
    const struct ggml_tensor * q = dst->src[0];
    const struct ggml_tensor * k = dst->src[1];
    const struct ggml_tensor * v = dst->src[2];
    const struct ggml_tensor * mask = dst->src[3];
    const struct ggml_tensor * rows = dst->src[5];
    const int64_t L = rows ? rows->ne[0] : k->ne[1];
    return q->ne[1] == 64 && q->ne[2] == 32 && k->ne[2] == 8 &&
        q->ne[0] == 64 && k->ne[0] == 64 && v->ne[0] == 64 &&
        dst->ne[3] == 1 && L > 0 && k->ne[1] > 0 &&
        q->nb[1] % sizeof(float) == 0 && q->nb[2] % sizeof(float) == 0 &&
        dst->nb[1] % sizeof(float) == 0 && dst->nb[2] % sizeof(float) == 0 &&
        k->nb[1] % sizeof(ggml_fp16_t) == 0 && k->nb[2] % sizeof(ggml_fp16_t) == 0 &&
        v->nb[1] % sizeof(ggml_fp16_t) == 0 && v->nb[2] % sizeof(ggml_fp16_t) == 0 &&
        (!mask || (mask->ne[0] >= L && mask->ne[2] == 1 && mask->ne[3] == 1 &&
                   mask->nb[1] % sizeof(ggml_fp16_t) == 0)) &&
        (!rows || (rows->ne[1] == 1 && rows->ne[2] == 1 && rows->ne[3] == 1));
}

static inline size_t ggml_fa_generated_stride(void) {
    // One CU processes a single KV head at a time: 64 tokens x 4 Q heads.
    // U/M/S (FP32), 3 x 256 mask (FP32), Q (FP16), K and optional V gather
    // (FP16, 256 history rows). P/alpha are microkernel-local stack scratch.
    const size_t bytes = sizeof(float)*(64*4*(64+2)+3*256)
                       + sizeof(ggml_fp16_t)*(64*4*64+2*256*64);
    return ((bytes+63)/64)*64;
}
