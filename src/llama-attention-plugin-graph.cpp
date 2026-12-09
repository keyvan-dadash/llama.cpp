#include "llama-attention-plugin.h"
#include "ggml.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <limits>

namespace {
// This is an ordinary attention replacement, NOT the old fused Q/attention/Wo
// graph. One stream, independent query/head tiles per worker. The library never receives GGML
// internals or creates worker threads. src[4/5] explicitly order both cache
// writes before the consumer. src[6] holds graph-lifetime scale metadata.
void attention_forward(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_ASSERT(nth > 0 && ith >= 0 && ith < nth && userdata);
    const auto * plugin = static_cast<const llama_attention_plugin *>(userdata);
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    GGML_ASSERT(q && k && v && dst->src[4] && dst->src[5] && dst->src[6]);
    GGML_ASSERT(q->data && k->data && v->data && dst->data && (!mask || mask->data));
    llama_attention_io io{};
    io.queries = static_cast<int32_t>(q->ne[2]);
    io.history = static_cast<int32_t>(v->ne[2]);
    std::memcpy(&io.scale,dst->src[6]->op_params,sizeof(io.scale));
    io.q = q->data; io.q_head = q->nb[1]; io.q_token = q->nb[2];
    io.columns = k->data; io.k_head = k->nb[2]; io.k_block = k->nb[3];
    io.v = v->data; io.v_head = v->nb[1]; io.v_token = v->nb[2];
    io.mask = mask ? static_cast<const uint16_t *>(mask->data) : nullptr;
    io.mask_row = mask ? mask->nb[1] : 0;
    io.out = dst->data; io.out_head = dst->nb[1]; io.out_token = dst->nb[2];
    try {
        plugin->execute(io,ggml_fp32_to_fp16_row,ggml_fp16_to_fp32_row,ith,nth);
    } catch (const std::exception & e) {
        GGML_ABORT("%s", e.what());
    }
}
} // namespace

ggml_tensor * llama_attention_plugin::build(ggml_context * ctx, ggml_tensor * q,
        ggml_tensor * columns, ggml_tensor * v, ggml_tensor * mask,
        ggml_tensor * k_ready, ggml_tensor * v_ready, float scale) const {
    GGML_ASSERT(ctx && q && columns && v && k_ready && v_ready);
    const auto & g = info(q->ne[2] == 1 ? FUSION_ATTENTION_DECODE : FUSION_ATTENTION_PREFILL);
    GGML_ASSERT(q->type == GGML_TYPE_F32 && q->ne[0] == g.dq && q->ne[1] == g.hn &&
            q->ne[2] > 0 && q->ne[2] <= std::numeric_limits<int32_t>::max() && q->ne[3] == 1 &&
            q->nb[0] == sizeof(float));
    GGML_ASSERT(v->type == GGML_TYPE_F16 && v->ne[0] == g.dv && v->ne[1] == g.hkv &&
            v->ne[2] > 0 && v->ne[2] <= std::numeric_limits<int32_t>::max() && v->ne[3] == 1 &&
            v->nb[0] == sizeof(uint16_t));
    GGML_ASSERT(columns->type == GGML_TYPE_F16 && columns->ne[0] == g.kcol &&
            columns->ne[1] == g.dq && columns->ne[2] == g.hkv &&
            columns->ne[3] >= (v->ne[2]+g.kcol-1)/g.kcol && ggml_is_contiguous(columns));
    GGML_ASSERT(mask && mask->type == GGML_TYPE_F16 && mask->nb[0] == sizeof(uint16_t) &&
            mask->ne[0] >= v->ne[2] && mask->ne[1] >= q->ne[2] && mask->ne[2] == 1 && mask->ne[3] == 1);
    GGML_ASSERT(std::isfinite(scale));
    auto * scale_desc = ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);
    std::memcpy(scale_desc->op_params,&scale,sizeof(scale));
    ggml_set_name(scale_desc,"attention_plugin_scale");
    ggml_tensor * args[] = {q,ggml_view_tensor(ctx,columns),v,mask,k_ready,v_ready,scale_desc};
    auto * dst = ggml_custom_4d(ctx,GGML_TYPE_F32,g.dv,g.hn,q->ne[2],1,args,7,
            attention_forward,GGML_N_TASKS_MAX,const_cast<llama_attention_plugin *>(this));
    ggml_set_name(dst,"fusion_attention");
    return dst;
}
