// Stage 6C.C: shared generated Qwen2 / Llama prefill adapter with RoPE factors. No new thread pool,
// no generated decode, no TCM, and no attempt to enforce panel cache waves.
#include "llama-graph.h"
#include "llama-model.h"

#if defined(LLAMA_FUSION_DLOPEN) && defined(__riscv) && defined(LLAMA_FUSION_RVV_REDUCE)
#include "llama-fusion.h"
#include "llama-fusion-abi.h"
#include "llama-fusion-profile.h"
#include "llama-kv-cache.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sched.h>
#include <vector>

void llama_fusion_reduce_rvv(const float * const * src, int active, float * dst, int64_t n);
void llama_fusion_reduce_residual_rvv(const float * const * src, int active, float * dst,
                                      int64_t n, const float * residual);

namespace {
constexpr int B = 32; // FusionQ8 / Q4_0 block size, not a model dimension
constexpr int CORES_PER_CG = 4;

// Model dimensions are runtime metadata on the host. The generated library
// remains specialized for the matching, loader-validated layer geometry.
struct fusion_geometry {
    int64_t n, hn, hkv, dq, dv, rope_dims;

    size_t q8_blocks() const { return size_t(n) / B; }
    size_t rope_pairs() const { return size_t(rope_dims) / 2; }
    size_t x_bytes() const { return q8_blocks() * sizeof(FusionQ8); }
    size_t cs_bytes() const { return rope_pairs() * sizeof(float); }
    size_t prepared_bytes_per_token() const { return x_bytes() + 2 * cs_bytes(); }
};

// Shared immutable graph metadata. Keep it within GGML_MAX_OP_PARAMS;
// dispatch borrows the same graph-lifetime storage used by prepare.
struct attention_config {
    float base, scale;
    fusion_geometry geometry;
    float attention_scale;
    int rope_mode; // Fusion ABI: 1 = split-half, 2 = interleaved
};
// Match GGML's contiguous FP32 frequency vector contract. A longer vector
// is harmless: full-head RoPE reads exactly rope_dims / 2 entries.
bool valid_rope_factors(const ggml_tensor * factors, const fusion_geometry & g) {
    return !factors || (factors->type == GGML_TYPE_F32 &&
            factors->ne[0] >= int64_t(g.rope_pairs()) && factors->ne[1] == 1 &&
            factors->ne[2] == 1 && factors->ne[3] == 1 &&
            factors->nb[0] == sizeof(float) && ggml_is_contiguous(factors));
}

struct dispatch_config {
    const llama_fusion * package;
    const llama_fusion::layer * layer;
    const void * attention_meta;
};

// Keep the userdata in graph metadata, just like the handwritten scaffold.
// This tensor is not a graph input and does not require a data allocation.
template<class T>
void * graph_userdata(ggml_context * ctx, const T & value) {
    ggml_tensor * meta = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 1);
    static_assert(sizeof(T) <= sizeof(meta->op_params), "Fusion graph metadata too large");
    std::memcpy(meta->op_params, &value, sizeof(value));
    return meta->op_params;
}

// Flat I8 storage: [X for all tokens][cos for all tokens][sin for all tokens].
// Separate arrays, NOT an interleaved per-token struct: ABI 2 expects dense
// X/cos/sin rows. Each task writes disjoint tokens in all three arrays.
void prepare(ggml_tensor * dst, int ith, int nth, void * userdata) {
    attention_config cfg;
    std::memcpy(&cfg, userdata, sizeof(cfg));
    const auto * x = dst->src[0];
    const auto * pos = dst->src[1];
    const auto * factors = dst->src[2]; // optional, explicit graph dependency
    const auto & g = cfg.geometry;
    const size_t q8_blocks = g.q8_blocks(), rope_pairs = g.rope_pairs(), x_bytes = g.x_bytes();
    const int64_t nt = x->ne[1];
    GGML_ASSERT(x->ne[0] == g.n && pos->ne[0] == nt);
    GGML_ASSERT(x->data && pos->data && dst->data && nth > 0);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(pos->type == GGML_TYPE_I32 && pos->nb[0] == sizeof(int32_t));
    GGML_ASSERT(dst->type == GGML_TYPE_I8 && ggml_is_contiguous(dst) &&
                size_t(dst->ne[0]) == size_t(nt) * g.prepared_bytes_per_token());
    GGML_ASSERT(valid_rope_factors(factors, g));
    GGML_ASSERT(!factors || factors->data);
    const float * ff = factors ? static_cast<const float *>(factors->data) : nullptr;
    // Values are only available reliably at execution time. Reject malformed
    // model factors rather than allowing NaNs into the generated attention.
    if (ff) {
        for (size_t j = 0; j < rope_pairs; ++j) {
            GGML_ASSERT(std::isfinite(ff[j]) && ff[j] > 0.0f);
        }
    }
    auto * base = static_cast<uint8_t *>(dst->data);
    auto * c = reinterpret_cast<float *>(base + size_t(nt) * x_bytes);
    auto * s = c + size_t(nt) * rope_pairs;
    // Same recurrence as ggml_rope_cache_init for plain NEOX or NORMAL RoPE with
    // ext_factor=0, attn_factor=1. The factor divides theta BEFORE scaling,
    // just as in GGML; it does not change the recurrence for the next pair.
    const float theta_scale = std::pow(cfg.base, -2.0f / float(g.rope_dims));
    for (int64_t t = ith; t < nt; t += nth) {
        const auto * row = reinterpret_cast<const float *>(
            static_cast<const uint8_t *>(x->data) + t * x->nb[1]);
        for (size_t b = 0; b < q8_blocks; ++b) {
            FusionQ8 q{};
            const float * values = row + b * B;
            float amax = 0.0f;
            for (int j = 0; j < B; ++j) {
                GGML_ASSERT(std::isfinite(values[j]));
                amax = std::max(amax, std::fabs(values[j]));
            }
            const float d = amax / 127.0f;
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            // Match the existing Q8_0 convention: round the scale to FP16,
            // then store it widened in the generated ABI's float field.
            q.scale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
            for (int j = 0; j < B; ++j) {
                const float v = std::nearbyint(values[j] * inv);
                q.qs[j] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, v)));
            }
            std::memcpy(base + size_t(t) * x_bytes + b * sizeof(q), &q, sizeof(q));
        }
        int32_t p;
        std::memcpy(&p, static_cast<const uint8_t *>(pos->data) + t * pos->nb[0], sizeof(p));
        float theta = float(p);
        for (size_t j = 0; j < rope_pairs; ++j) {
            const float angle = cfg.scale * (ff ? theta / ff[j] : theta);
            c[size_t(t) * rope_pairs + j] = std::cos(angle);
            s[size_t(t) * rope_pairs + j] = std::sin(angle);
            theta *= theta_scale;
        }
    }
}

// One logical worker per GGML thread, across one or two computing groups.
// Each thread traverses ALL macro-tiles for its own worker, using a single
// scratch allocation for the whole callback. The next graph node provides
// the barrier before any partial-Y reduction.
void prefill(ggml_tensor * parts, int ith, int nth, void * userdata) {
    dispatch_config cfg;
    std::memcpy(&cfg, userdata, sizeof(cfg));
    const auto & f = *cfg.package;
    const auto & l = *cfg.layer;
    attention_config attn;
    std::memcpy(&attn, cfg.attention_meta, sizeof(attn));
    const auto & g = attn.geometry;
    const size_t q8_blocks = g.q8_blocks(), rope_pairs = g.rope_pairs(), x_bytes = g.x_bytes();
    if (nth != f.worker_count || ith < 0 || ith >= nth) {
        GGML_ABORT("Fusion: generated prefill needs exactly the package worker count in GGML threads");
    }
    const auto * prepared = parts->src[0];
    const auto * k = parts->src[1];
    const auto * v = parts->src[2];
    const auto * mask = parts->src[3];
    const auto * bias = parts->src[4];
    GGML_ASSERT(parts->src[5] && parts->src[6]); // ordered K/V store dependencies
    GGML_ASSERT(prepared->data && k->data && v->data && mask->data && parts->data);
    GGML_ASSERT(ggml_is_contiguous(prepared) && ggml_is_contiguous(parts) &&
                ggml_is_contiguous(k) && ggml_is_contiguous(mask));
    GGML_ASSERT(parts->type == GGML_TYPE_F32 && parts->ne[0] == g.n && parts->ne[2] == nth && parts->ne[3] == 1);
    const int64_t nt = parts->ne[1];
    const int64_t history = mask->ne[0];
    // V is a view of visible slots, not the full allocation. Its stream
    // stride retains the true allocated capacity even when ne[3] == 1.
    GGML_ASSERT(v->type == GGML_TYPE_F16 && v->ne[0] == g.dv && v->ne[1] == g.hkv &&
                v->ne[2] == history && v->ne[3] == 1 && v->nb[0] == sizeof(uint16_t) &&
                v->nb[1] == size_t(g.dv) * sizeof(uint16_t) && v->nb[2] == size_t(g.hkv) * g.dv * sizeof(uint16_t) &&
                v->nb[3] % v->nb[2] == 0);
    const size_t capacity = v->nb[3] / v->nb[2];
    GGML_ASSERT(capacity <= size_t(std::numeric_limits<int>::max()) && history > 0 &&
                uint64_t(history) <= capacity && k->type == GGML_TYPE_F16 &&
                k->ne[0] == l.kcol && k->ne[1] == g.dq && k->ne[3] == g.hkv &&
                size_t(k->ne[2]) == (capacity + l.kcol - 1) / l.kcol);
    GGML_ASSERT(mask->type == GGML_TYPE_F32 && mask->ne[1] == nt && mask->ne[2] == 1 && mask->ne[3] == 1);
    GGML_ASSERT(!bias || (bias->data && bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias) == g.hn * g.dq));
    GGML_ASSERT(size_t(prepared->ne[0]) == size_t(nt) * g.prepared_bytes_per_token());
    const auto * bytes = static_cast<const uint8_t *>(prepared->data);
    const auto * x = reinterpret_cast<const FusionQ8 *>(bytes);
    const auto * c = reinterpret_cast<const float *>(bytes + size_t(nt) * x_bytes);
    const auto * s = c + size_t(nt) * rope_pairs;
    auto * out = reinterpret_cast<float *>(static_cast<uint8_t *>(parts->data) + size_t(ith) * parts->nb[2]);
    const auto & w = l.workers.at(ith);
    // Ordinary host memory, private and 64-byte aligned. No scratch tensor
    // shared between workers, and no allocation for an idle worker.
    GGML_ASSERT(w.scratch_bytes <= std::numeric_limits<size_t>::max() - 63);
    std::vector<uint8_t> storage(w.scratch_bytes ? w.scratch_bytes + 63 : 0);
    void * scratch = w.scratch_bytes ? reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(storage.data()) + 63) & ~uintptr_t(63)) : nullptr;
    const int64_t profile_depth = fusion_profile::depth();
    const bool profiling = profile_depth >= 0 && history > profile_depth;
    fusion_profile::worker_sample sample{};
    if (profiling) {
        GGML_ASSERT(f.phase);
        sample.begin = fusion_profile::now_ns();
    }
    for (int64_t t = 0; t < nt; t += l.macro_tokens) {
        FusionArgs a{};
        a.ntokens = int(std::min<int64_t>(l.macro_tokens, nt - t));
        a.history = int(history);
        a.kv_capacity = int(capacity);
        a.x = x + size_t(t) * q8_blocks;
        a.wq = w.wq;
        a.wo = w.wo;
        a.q_bias = bias ? static_cast<const float *>(bias->data) : nullptr;
        a.rope_mode = attn.rope_mode;
        a.cos = c + size_t(t) * rope_pairs;
        a.sin = s + size_t(t) * rope_pairs;
        a.k = static_cast<const _Float16 *>(k->data);
        a.v = static_cast<const _Float16 *>(v->data);
        a.mask = static_cast<const float *>(mask->data) + size_t(t) * history;
        a.attention_scale = attn.attention_scale;
        a.partial_y = out + size_t(t) * g.n;
        if (profiling) {
            // Same scratch and same worker-local order; no extra barriers.
            for (int phase = 0; phase < 3; ++phase) {
                const auto begin = fusion_profile::now_ns();
                const int rc = f.phase(l.group, ith, phase, &a, scratch);
                sample.ns[phase] += fusion_profile::now_ns() - begin;
                if (rc != 0) GGML_ABORT("Fusion: profiling phase rejected invocation");
            }
        } else if (f.prefill(l.group, ith, &a, scratch) != 0) {
            GGML_ABORT("Fusion: generated prefill rejected invocation (check VLEN, ABI and worker placement)");
        }
    }
    if (profiling) {
        sample.end = fusion_profile::now_ns();
        fusion_profile::record(parts, {l.group, l.macro_tokens, nt, history, nth}, ith, sample);
    }
    // Report each worker once after an actual multi-tile prefill. The CPU
    // is an observation, not an affinity guarantee: use strict CPU masks.
    static std::atomic<unsigned> reported{0};
    const unsigned bit = 1u << ith; // the graph admits only 4 or 8 workers
    if (nt > l.macro_tokens && !(reported.load(std::memory_order_relaxed) & bit) &&
            !(reported.fetch_or(bit, std::memory_order_relaxed) & bit)) {
        LLAMA_LOG_INFO("Fusion: generated prefill executed worker %d (cpu=%d, workers=%d, T=%d, tokens=%lld, history=%lld, capacity=%zu)\n",
                ith, sched_getcpu(), nth, l.macro_tokens, (long long) nt, (long long) history, capacity);
    }
}

void reduce(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto * parts = dst->src[0];
    const auto * residual = dst->src[1];
    GGML_ASSERT(parts->data && dst->data && ggml_is_contiguous(parts) && ggml_is_contiguous(dst));
    const int64_t workers = parts->ne[2];
    GGML_ASSERT(parts->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                (workers == CORES_PER_CG || workers == 2 * CORES_PER_CG) &&
                parts->ne[0] == dst->ne[0] && parts->ne[1] == dst->ne[1] && parts->ne[3] == 1);
    const int64_t count = dst->ne[0] * dst->ne[1];
    const float * p = static_cast<const float *>(parts->data);
    float * y = static_cast<float *>(dst->data);
    const float * x = nullptr;
    if (residual) {
        GGML_ASSERT(residual->data && residual->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(residual) && ggml_are_same_shape(residual, dst));
        x = static_cast<const float *>(residual->data);
        static std::atomic<bool> reported{false};
        if (ith == 0 && !reported.load(std::memory_order_relaxed) &&
                !reported.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_INFO("Fusion: RVV partial Y + residual reduction executed\n");
        }
    }
    // Partition the output, not the summands, to avoid atomic additions.
    const int64_t begin = count * ith / nth, end = count * (ith + 1) / nth;
    const llama_fusion::layer * l;
    std::memcpy(&l, userdata, sizeof(l));
    GGML_ASSERT(l && l->macro_tokens > 0 && l->workers.size() == size_t(workers));
    GGML_ASSERT(l->reduce_masks.empty() || l->reduce_masks.size() == size_t(l->macro_tokens));
    const int64_t width = dst->ne[0];
    const unsigned all = (1u << workers) - 1u;
    const auto mask_at = [&](int64_t t) -> unsigned {
        return l->reduce_masks.empty() ? all : l->reduce_masks[t % l->macro_tokens];
    };
    // The producer repeats the same ownership on each macro-tile,
    // truncating the final tile. Coalesce consecutive rows with the
    // same mask; retain disjoint output ranges even at thread tails.
    for (int64_t i = begin; i < end;) {
        const unsigned mask = mask_at(i / width);
        GGML_ASSERT(mask && (mask & ~all) == 0);
        int64_t stop = std::min(end, (i / width + 1) * width);
        while (stop < end && mask_at(stop / width) == mask) {
            stop = std::min(end, stop + width);
        }
        const float * src[2 * CORES_PER_CG];
        int active = 0;
        for (int w = 0; w < workers; ++w) {
            if (mask & (1u << w)) src[active++] = p + int64_t(w) * count + i;
        }
        if (x) {
            llama_fusion_reduce_residual_rvv(src, active, y + i, stop - i, x + i);
        } else {
            llama_fusion_reduce_rvv(src, active, y + i, stop - i);
        }
        i = stop;
    }
}
} // namespace
#endif

ggml_tensor * llm_graph_context::build_attn_fusion(
        const llama_model & model, const llama_layer & layer,
        ggml_tensor * x_norm, ggml_tensor * inp_pos,
        llm_graph_input_attn_kv * inp, ggml_tensor * rope_factors,
        float kq_scale, int il, ggml_tensor * residual) const {
#if !defined(LLAMA_FUSION_DLOPEN) || !defined(__riscv) || !defined(LLAMA_FUSION_RVV_REDUCE)
    (void) model; (void) layer; (void) x_norm; (void) inp_pos; (void) inp;
    (void) rope_factors; (void) kq_scale; (void) il; (void) residual;
    return nullptr;
#else
    const char * enabled = std::getenv("LLAMA_FUSION_PREFILL");
    if (!model.fusion || !enabled || std::strcmp(enabled, "1") != 0 || n_tokens <= 1) return nullptr;
    const auto & f = *model.fusion;
    const auto & l = f.layers.at(il);
    const auto skip = [&](const char * why) -> ggml_tensor * {
        if (il == 0) LLAMA_LOG_WARN("Fusion: generated prefill not selected: %s; using GGML\n", why);
        return nullptr;
    };
    if (f.vlen_bits != 1024 || (f.computing_groups != 1 && f.computing_groups != 2) ||
            f.cores_per_cg != CORES_PER_CG || f.worker_count != f.computing_groups * CORES_PER_CG ||
            cparams.n_threads != f.worker_count || cparams.n_threads_batch != f.worker_count) {
        return skip("requires one or two four-core CGs, VLEN1024 and thread counts matching the package");
    }
    // The loader has already checked N/Hn/Hkv/Dq/Dv against hparams for this
    // exact layer. Use those same per-layer values, not the Qwen2 test shape.
    const fusion_geometry g{hparams.n_embd, hparams.n_head(il), hparams.n_head_kv(il),
                            hparams.n_embd_head_k(il), hparams.n_embd_head_v(il), hparams.n_rot(il)};
    if (g.n <= 0 || g.n % B != 0 || g.hn <= 0 || g.hkv <= 0 || g.hn % g.hkv != 0 ||
            g.dq <= 0 || g.dv <= 0 || (g.hn * g.dv) % B != 0 ||
            g.rope_dims != g.dq || g.rope_dims % 2 != 0) {
        return skip("unsupported projection or rotary dimensions");
    }
    // Both current architecture graphs use uniform head dimensions. Do not
    // accept a layer that disagrees with the calling graph's geometry.
    if (g.n != n_embd || g.hn != n_head || g.hkv != n_head_kv || g.dq != n_embd_head_k ||
            g.dv != n_embd_head_v || g.rope_dims != n_rot) {
        return skip("layer geometry differs from the current graph geometry");
    }
    if (l.group < 0 || l.macro_tokens <= 0 || l.kcol <= 0 || l.workers.size() != size_t(f.worker_count) || !f.prefill ||
            l.rope_dims != g.rope_dims || l.q_norm) return skip("layer not covered by supported plan geometry");
    // The calling architecture owns attention semantics. Use its selected
    // frequency vector for both Q preparation and GGML K RoPE. Unsupported
    // layouts must fall back before constructing the cache stores.
    if (!valid_rope_factors(rope_factors, g)) return skip("unsupported RoPE frequency-factor tensor");
    int fusion_rope_mode;
    switch (rope_type) {
        case GGML_ROPE_TYPE_NEOX:   fusion_rope_mode = 1; break;
        case GGML_ROPE_TYPE_NORMAL: fusion_rope_mode = 2; break;
        default: return skip("unsupported RoPE pairing");
    }
    if ((arch != LLM_ARCH_QWEN2 && arch != LLM_ARCH_LLAMA) ||
            hparams.use_kq_norm || hparams.is_swa(il) ||
            !std::isfinite(kq_scale) || kq_scale <= 0.0f ||
            cparams.training || !cparams.causal_attn || !cparams.flash_attn || ubatch.n_seqs_unq != 1 ||
            ext_factor != 0.0f || attn_factor != 1.0f ||
            !std::isfinite(freq_base) || freq_base <= 0.0f || !std::isfinite(freq_scale) || freq_scale <= 0.0f ||
            hparams.f_max_alibi_bias != 0.0f || hparams.f_clamp_kqv > 0.0f || hparams.attn_soft_cap ||
            !loras->empty() || hdmd ||
            !backend_cpu || ggml_backend_dev_type(model.dev_layer(il)) != GGML_BACKEND_DEVICE_TYPE_CPU ||
            !layer.wq || !layer.wk || !layer.wv || !layer.wo || layer.wqkv ||
            layer.wq_s || layer.wk_s || layer.wv_s || layer.wo_s || layer.attn_q_norm || layer.attn_k_norm ||
            layer.wq->type != GGML_TYPE_Q4_0 || layer.wo->type != GGML_TYPE_Q4_0 ||
            (prec_policy && (!prec_policy->prec_acc.empty() || !prec_policy->prec_src1.empty()))) {
        return skip("unsupported model attention, RoPE, precision policy or CPU configuration");
    }
    // Separate projections must match the validated geometry. In particular,
    // Wo consumes Hn * Dv, which need not equal the query width Hn * Dq.
    if (layer.wq->ne[0] != g.n || layer.wq->ne[1] != g.hn * g.dq ||
            layer.wk->ne[0] != g.n || layer.wk->ne[1] != g.hkv * g.dq ||
            layer.wv->ne[0] != g.n || layer.wv->ne[1] != g.hkv * g.dv ||
            layer.wo->ne[0] != g.hn * g.dv || layer.wo->ne[1] != g.n) {
        return skip("projection tensor shape disagrees with layer geometry");
    }
    if (!x_norm || x_norm->type != GGML_TYPE_F32 || x_norm->ne[0] != g.n || x_norm->ne[1] != n_tokens ||
            x_norm->ne[2] != 1 || x_norm->ne[3] != 1 || x_norm->nb[0] != sizeof(float) ||
            !inp_pos || inp_pos->type != GGML_TYPE_I32 || inp_pos->ne[0] != n_tokens || inp_pos->nb[0] != sizeof(int32_t) ||
            (layer.wq_b && (layer.wq_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(layer.wq_b) || ggml_nelements(layer.wq_b) != g.hn * g.dq)) ||
            !inp || !inp->mctx || !inp->self_attn_mask.raw || inp->self_attn_mask.rows ||
            inp->mctx->type_k() != GGML_TYPE_F16 || inp->mctx->type_v() != GGML_TYPE_F16 ||
            (il < (int) inp->self_k_rot.size() && inp->self_k_rot[il]) ||
            (il < (int) inp->self_v_rot.size() && inp->self_v_rot[il])) {
        return skip("unsupported activation, bias, mask or cache layout");
    }
    auto * mask = inp->self_attn_mask.raw;
    auto * k_columns = inp->mctx->get_k_columns(il);
    if (!k_columns || k_columns->type != GGML_TYPE_F16 || k_columns->ne[0] != l.kcol ||
            k_columns->ne[1] != g.dq || k_columns->ne[3] != g.hkv || !ggml_is_contiguous(k_columns) ||
            (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) ||
            mask->ne[0] != inp->mctx->get_n_kv() || mask->ne[0] <= 0 ||
            mask->ne[1] != n_tokens || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return skip("missing K columns or incompatible raw mask");
    }
    auto * v_cache = inp->mctx->get_v(ctx0, il);
    if (v_cache->type != GGML_TYPE_F16 || v_cache->ne[0] != g.dv || v_cache->ne[1] != g.hkv ||
            v_cache->ne[2] != mask->ne[0] || v_cache->ne[3] != 1 || v_cache->nb[0] != sizeof(uint16_t) ||
            v_cache->nb[1] != size_t(g.dv) * sizeof(uint16_t) || v_cache->nb[2] != size_t(g.hkv) * g.dv * sizeof(uint16_t) ||
            v_cache->nb[3] % v_cache->nb[2] != 0 || size_t(v_cache->ne[2]) > v_cache->nb[3] / v_cache->nb[2] ||
            size_t(k_columns->ne[2]) != (v_cache->nb[3] / v_cache->nb[2] + l.kcol - 1) / l.kcol) {
        return skip("incompatible V stride or K capacity");
    }
    // All guards above this point: no generated cache writes before fallback.
    // Ordinary K/V projection, bias, K RoPE, and actual cache-slot writes.
    auto * k_cur = build_lora_mm(layer.wk, x_norm);
    if (layer.wk_b) k_cur = ggml_add(ctx0, k_cur, layer.wk_b);
    k_cur = ggml_reshape_3d(ctx0, k_cur, g.dq, g.hkv, n_tokens);
    k_cur = ggml_rope_ext(ctx0, k_cur, inp_pos, rope_factors, n_rot, rope_type, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    cb(k_cur, "fusion_Kcur", il);
    auto * v_cur = build_lora_mm(layer.wv, x_norm);
    if (layer.wv_b) v_cur = ggml_add(ctx0, v_cur, layer.wv_b);
    v_cur = ggml_reshape_3d(ctx0, v_cur, g.dv, g.hkv, n_tokens);
    cb(v_cur, "fusion_Vcur", il);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);
    auto * k_store = inp->mctx->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il);
    auto * v_store = inp->mctx->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il);
    ggml_build_forward_expand(gf, k_store);
    ggml_build_forward_expand(gf, v_store);
    k_columns = ggml_view_tensor(ctx0, k_columns);

    // Use the existing GGML mask, including all padded/inactive slots.
    // With -fa on this is normally FP16; cast -inf exactly to FP32.
    if (mask->type != GGML_TYPE_F32) mask = ggml_cast(ctx0, mask, GGML_TYPE_F32);
    if (!ggml_is_contiguous(mask)) mask = ggml_cont(ctx0, mask);
    void * attention_meta = graph_userdata(ctx0, attention_config{freq_base, freq_scale, g, kq_scale, fusion_rope_mode});
    ggml_tensor * prep_args[] = { x_norm, inp_pos, rope_factors };
    auto * prepared = ggml_custom_4d(ctx0, GGML_TYPE_I8,
            int64_t(n_tokens) * int64_t(g.prepared_bytes_per_token()), 1, 1, 1,
            prep_args, rope_factors ? 3 : 2, prepare, GGML_N_TASKS_MAX, attention_meta);
    ggml_set_name(prepared, "fusion_prepared_x_rope");
    ggml_backend_sched_set_tensor_backend(sched, prepared, backend_cpu);

    // Seven explicit graph inputs include the two producers. In particular,
    // reading a view of persistent K columns alone would not order the writes.
    ggml_tensor * args[] = { prepared, k_columns, v_cache, mask, layer.wq_b, k_store, v_store };
    auto * parts = ggml_custom_4d(ctx0, GGML_TYPE_F32, g.n, n_tokens, f.worker_count, 1,
            args, 7, prefill, GGML_N_TASKS_MAX, graph_userdata(ctx0, dispatch_config{&f, &l, attention_meta}));
    ggml_set_name(parts, "fusion_generated_partial_y");
    ggml_backend_sched_set_tensor_backend(sched, parts, backend_cpu);
    // The Llama caller supplies residual only for a bias-free, unpruned output.
    GGML_ASSERT(!residual || !layer.wo_b);
    ggml_tensor * red_args[] = { parts, residual };
    auto * y = ggml_custom_4d(ctx0, GGML_TYPE_F32, g.n, n_tokens, 1, 1,
            red_args, residual ? 2 : 1, reduce, GGML_N_TASKS_MAX, graph_userdata(ctx0, &l));
    ggml_set_name(y, residual ? "fusion_generated_reduce_residual" : "fusion_generated_reduce");
    ggml_backend_sched_set_tensor_backend(sched, y, backend_cpu);
    if (layer.wo_b) y = ggml_add(ctx0, y, layer.wo_b);
    cb(y, residual ? "fusion_generated_residual_out" : "fusion_generated_attn_out", il);
    ggml_build_forward_expand(gf, y);
    return y;
#endif
}
