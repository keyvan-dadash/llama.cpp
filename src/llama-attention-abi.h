#pragma once
/* Standalone attention ABI v1. Shared verbatim with FusionGen. No GGML,
 * RVV, C++ types, weights, allocation, or scheduling across this boundary. */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FUSION_ATTENTION_ABI_VERSION 1u
#define FUSION_ATTENTION_PREFILL 0
#define FUSION_ATTENTION_DECODE 1

struct fusion_attention_info {
    uint32_t struct_size;
    int32_t vlen_bits;
    int32_t hn, hkv, dq, dv, kcol;
    int32_t tokens, heads, bk, bv, feature_groups, history_group;
};

/* One query microtile, one KV head, one group of history blocks.
 * FP16 pointers refer to IEEE binary16 storage; strides are in elements.
 * All per-query pointer arrays use index t*info.heads+h (even for tails).
 * kb[b] is the start of logical BK block b in the physical K-column cache.
 * Supply either additive FP32 mask rows or visible prefix lengths, not both.
 * Null mask AND null visible means every position is visible.
 * Caller initializes m=-inf,l=0,u=0, retains state and normalizes u/l.
 * No pointers may be retained by the plugin after return. */
struct fusion_attention_args {
    uint32_t struct_size;
    int32_t nt, nh, len;
    const void *const * kb;
    int32_t kstride;
    const void * vc;
    size_t vstride;
    const float *const * mask;
    float scale;
    const void *const * q;
    float *const * u;
    float *const * m;
    float *const * l;
    const int32_t * visible;
};

/* Metadata functions must be callable without executing RVV instructions.
 * get_info: caller sets struct_size; callee checks it and fills the struct.
 * update: 0=success, -1=invalid input, -2=runtime VLEN mismatch.
 * A requested plugin failure is fatal; there is no silent fallback. */
uint32_t fusion_attention_abi_version(void);
int fusion_attention_get_info(int mode, struct fusion_attention_info * out);
int fusion_attention_update(int mode, const struct fusion_attention_args * args);

#ifdef __cplusplus
}
#endif
