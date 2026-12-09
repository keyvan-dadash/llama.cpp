#pragma once
#include "llama-attention-abi.h"

#include <memory>
#include <string>

struct ggml_context;
struct ggml_tensor;

// Adapter-side IO. Q and output [feature,query-head,token], V
// [feature,kv-head,slot], K columns [lane,dimension,kv-head,block].
// All strides here are BYTES. Mask is FP16 [slot,token] or null.
struct llama_attention_io {
    int32_t queries, history;
    float scale;
    const void * q;
    size_t q_head, q_token;
    const void * columns;
    size_t k_head, k_block;
    const void * v;
    size_t v_head, v_token;
    const uint16_t * mask;
    size_t mask_row;
    void * out;
    size_t out_head, out_token;
};

struct llama_attention_plugin {
    using narrow_fn = void (*)(const float *, uint16_t *, int64_t);
    using widen_fn = void (*)(const uint16_t *, float *, int64_t);
    static std::unique_ptr<llama_attention_plugin> load(const std::string & path);
    ~llama_attention_plugin();
    llama_attention_plugin(const llama_attention_plugin &) = delete;
    llama_attention_plugin & operator=(const llama_attention_plugin &) = delete;

    const fusion_attention_info & info(int mode) const { return infos[mode]; }
    void execute(const llama_attention_io & io, narrow_fn narrow, widen_fn widen,
            int ith = 0, int nth = 1) const;
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * q, ggml_tensor * columns,
            ggml_tensor * v, ggml_tensor * mask, ggml_tensor * k_ready,
            ggml_tensor * v_ready, float scale) const;

private:
    llama_attention_plugin() = default;
    void * library = nullptr;
    fusion_attention_info infos[2] = {};
    using update_fn = int (*)(int, const fusion_attention_args *);
    update_fn update = nullptr;
};
