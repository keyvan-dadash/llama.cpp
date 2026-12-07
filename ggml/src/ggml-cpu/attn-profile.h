#pragma once

// Benchmark-only CPU operator timing. This header is included in ggml-cpu.c
// after its atomic definitions. Only worker 0 writes the counters. The
// controller is called between synchronized, serial llama-bench graphs.
// No new thread barriers, per-worker clock reads or per-node logging.
#include "ggml-cpu.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

// Preserve the original seven attention buckets and their subtotal.
// The additional buckets cover the executed CPU graph of dense Llama.
enum attn_profile_kind {
    ATTN_PROFILE_NONE = -1,
    ATTN_PROFILE_Q,
    ATTN_PROFILE_FA,
    ATTN_PROFILE_WO,
    ATTN_PROFILE_FUSED,
    ATTN_PROFILE_Q_ROPE,
    ATTN_PROFILE_PREPARE,
    ATTN_PROFILE_REDUCE,
    ATTN_PROFILE_K,
    ATTN_PROFILE_V,
    ATTN_PROFILE_K_ROPE,
    ATTN_PROFILE_K_WRITE,
    ATTN_PROFILE_V_WRITE,
    ATTN_PROFILE_K_COLUMNS,
    ATTN_PROFILE_FFN_UP,
    ATTN_PROFILE_FFN_GATE,
    ATTN_PROFILE_FFN_DOWN,
    ATTN_PROFILE_FFN_SWIGLU,
    ATTN_PROFILE_NORM,
    ATTN_PROFILE_ATTN_RESIDUAL,
    ATTN_PROFILE_FFN_RESIDUAL,
    ATTN_PROFILE_EMBED,
    ATTN_PROFILE_LOGITS,
    ATTN_PROFILE_ROW_SELECT,
    ATTN_PROFILE_COPY,
    ATTN_PROFILE_OTHER,
    ATTN_PROFILE_COUNT,
};

static const char * const attn_profile_names[ATTN_PROFILE_COUNT] = {
    "Q_projection", "FlashAttention", "Wo_projection", "Fused_operator",
    "Q_RoPE", "Fused_prepare", "Fused_reduce",
    "K_projection", "V_projection", "K_RoPE", "K_cache_write",
    "V_cache_write", "K_columns_store",
    "FFN_up", "FFN_gate", "FFN_down", "FFN_SwiGLU",
    "RMSNorm", "Attn_residual", "FFN_residual",
    "Embedding", "Vocabulary_projection", "Row_select", "Layout_copy_cast",
    "Other_compute",
};

struct attn_profile_sample {
    uint64_t calls;
    uint64_t us;
};

static atomic_bool attn_profile_active = false;
static struct attn_profile_sample attn_profile_samples[ATTN_PROFILE_COUNT];

// History extent seen by the operator, including masked/padded columns.
// This is not a count of valid keys or physical cache misses.
static struct {
    uint64_t calls;
    uint64_t min_cols, max_cols, sum_cols;
    uint64_t min_queries, max_queries;
} attn_profile_shape;

static void attn_profile_observe_shape(int64_t queries, int64_t cols) {
    if (queries <= 0 || cols <= 0) {
        return;
    }
    const uint64_t q = (uint64_t)queries, l = (uint64_t)cols;
    if (!attn_profile_shape.calls || l < attn_profile_shape.min_cols) attn_profile_shape.min_cols = l;
    if (!attn_profile_shape.calls || q < attn_profile_shape.min_queries) attn_profile_shape.min_queries = q;
    if (l > attn_profile_shape.max_cols) attn_profile_shape.max_cols = l;
    if (q > attn_profile_shape.max_queries) attn_profile_shape.max_queries = q;
    attn_profile_shape.sum_cols += l;
    attn_profile_shape.calls++;
}

static bool attn_profile_ends_with(const char * name, const char * suffix) {
    const size_t n = strlen(name), s = strlen(suffix);
    return n >= s && strcmp(name+n-s, suffix) == 0;
}

// Graph callbacks append "-<layer>" (or no suffix for the final output).
static bool attn_profile_named(const char * name, const char * base) {
    const size_t n = strlen(base);
    return strncmp(name, base, n) == 0 && (name[n] == '\0' || name[n] == '-');
}

static enum attn_profile_kind attn_profile_classify(const struct ggml_tensor * node) {
    const char * name = node->name;
    if (node->op == GGML_OP_MUL_MAT && node->src[0]) {
        // Match weights before the output callback, which may rename nodes.
        const char * weight = node->src[0]->name;
        if (attn_profile_ends_with(weight, ".attn_q.weight"))      return ATTN_PROFILE_Q;
        if (attn_profile_ends_with(weight, ".attn_k.weight"))      return ATTN_PROFILE_K;
        if (attn_profile_ends_with(weight, ".attn_v.weight"))      return ATTN_PROFILE_V;
        if (attn_profile_ends_with(weight, ".attn_output.weight")) return ATTN_PROFILE_WO;
        if (attn_profile_ends_with(weight, ".ffn_up.weight"))      return ATTN_PROFILE_FFN_UP;
        if (attn_profile_ends_with(weight, ".ffn_gate.weight"))    return ATTN_PROFILE_FFN_GATE;
        if (attn_profile_ends_with(weight, ".ffn_down.weight"))    return ATTN_PROFILE_FFN_DOWN;
        if (strcmp(weight, "output.weight") == 0 ||
            strcmp(weight, "token_embd.weight") == 0 ||
            attn_profile_named(name, "result_output")) {
            return ATTN_PROFILE_LOGITS;
        }
    }
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        // Same history extent used by the standalone generated adapter.
        if (node->src[0] && node->src[1]) {
            const int64_t cols = node->src[5] ? node->src[5]->ne[0] : node->src[1]->ne[1];
            attn_profile_observe_shape(node->src[0]->ne[1], cols);
        }
        return ATTN_PROFILE_FA;
    }
    if (node->op == GGML_OP_ROPE) {
        if (attn_profile_named(name, "Qcur")) return ATTN_PROFILE_Q_ROPE;
        if (attn_profile_named(name, "Kcur") || attn_profile_named(name, "fusion_Kcur")) {
            return ATTN_PROFILE_K_ROPE;
        }
    }
    if (node->op == GGML_OP_SET_ROWS && node->src[1]) {
        // In cpy_k/cpy_v, src[1] is the named cache-slot index tensor.
        if (strcmp(node->src[1]->name, "attn_inp_k_idxs") == 0) return ATTN_PROFILE_K_WRITE;
        if (strcmp(node->src[1]->name, "attn_inp_v_idxs") == 0) return ATTN_PROFILE_V_WRITE;
    }
    if (node->op == GGML_OP_CUSTOM) {
        if (strcmp(name, "fusion_generated_partial_y") == 0) {
            // Fused prefill receives the full padded mask as src[3].
            if (node->src[3]) attn_profile_observe_shape(node->ne[1], node->src[3]->ne[0]);
            return ATTN_PROFILE_FUSED;
        }
        if (strcmp(name, "fusion_prepared_x_rope") == 0) return ATTN_PROFILE_PREPARE;
        if (strcmp(name, "fusion_store_k_columns") == 0 || strcmp(name, "rvv1024_store_k_columns") == 0) {
            return ATTN_PROFILE_K_COLUMNS;
        }
        // The output callback may rename the reduce (including residual).
        if (node->src[0] && strcmp(node->src[0]->name, "fusion_generated_partial_y") == 0) {
            return ATTN_PROFILE_REDUCE;
        }
    }
    if (node->op == GGML_OP_GLU && attn_profile_named(name, "ffn_swiglu")) {
        return ATTN_PROFILE_FFN_SWIGLU;
    }
    // ggml_cpu_try_fuse_ops already combines RMS_NORM + MUL when legal.
    // Charge that fused dispatch here; when unfused, count the separate
    // norm-weight MUL here too. Do not separately count skipped nodes.
    if (node->op == GGML_OP_RMS_NORM) return ATTN_PROFILE_NORM;
    if (node->op == GGML_OP_MUL) {
        if (attn_profile_named(name, "attn_norm") || attn_profile_named(name, "ffn_norm") ||
            attn_profile_named(name, "result_norm")) return ATTN_PROFILE_NORM;
        for (int i = 0; i < 2; ++i) {
            if (node->src[i] && attn_profile_ends_with(node->src[i]->name, "_norm.weight")) {
                return ATTN_PROFILE_NORM;
            }
        }
    }
    if (node->op == GGML_OP_ADD) {
        if (attn_profile_named(name, "ffn_inp")) return ATTN_PROFILE_ATTN_RESIDUAL;
        // build_cvec can return the same tensor, then cb renames it l_out.
        if (attn_profile_named(name, "ffn_out") || attn_profile_named(name, "l_out")) {
            return ATTN_PROFILE_FFN_RESIDUAL;
        }
    }
    if (node->op == GGML_OP_GET_ROWS) {
        if (node->src[0] && strcmp(node->src[0]->name, "token_embd.weight") == 0) return ATTN_PROFILE_EMBED;
        return ATTN_PROFILE_ROW_SELECT;
    }
    if (node->op == GGML_OP_CPY || node->op == GGML_OP_CONT || node->op == GGML_OP_DUP) {
        return ATTN_PROFILE_COPY;
    }
    // The existing graph loop excludes empty/non-compute nodes. Account for
    // every remaining dispatch, even if its Llama-specific name is unknown.
    return ATTN_PROFILE_OTHER;
}

static void attn_profile_record(enum attn_profile_kind kind, int64_t begin_us) {
    const int64_t end_us = ggml_time_us();
    GGML_ASSERT(kind >= 0 && kind < ATTN_PROFILE_COUNT && end_us >= begin_us);
    attn_profile_samples[kind].calls++;
    attn_profile_samples[kind].us += (uint64_t)(end_us - begin_us);
}

static void attn_profile_print_row(const char * name, uint64_t calls, uint64_t us,
        uint64_t tokens, uint64_t wall_ns) {
    fprintf(stderr, "ATTN_PROFILE %-20s %10" PRIu64 " %12.3f %12.4f %9.2f%%\n",
            name, calls, (double)us/1000.0, (double)us/(1000.0*(double)tokens),
            100000.0*(double)us/(double)wall_ns);
}

static void attn_profile_print(uint64_t tokens, uint64_t wall_ns) {
    GGML_ASSERT(tokens > 0 && wall_ns > 0);
    fprintf(stderr, "\nATTN_PROFILE measured_prompt_tokens=%" PRIu64 " wall_ms=%.3f\n",
            tokens, (double)wall_ns/1.0e6);
    fprintf(stderr, "ATTN_PROFILE %-20s %10s %12s %12s %10s\n",
            "operator", "calls", "total_ms", "ms/token", "wall_share");
    uint64_t unfused_us = 0, unfused_calls = 0, all_us = 0, all_calls = 0;
    uint64_t original_us = 0, original_calls = 0, ffn_us = 0, ffn_calls = 0;
    uint64_t ffn_mm_us = 0, ffn_mm_calls = 0;
    for (int k = 0; k < ATTN_PROFILE_COUNT; ++k) {
        const struct attn_profile_sample s = attn_profile_samples[k];
        if (!s.calls) {
            continue;
        }
        attn_profile_print_row(attn_profile_names[k], s.calls, s.us, tokens, wall_ns);
        if (k == ATTN_PROFILE_Q || k == ATTN_PROFILE_FA || k == ATTN_PROFILE_WO) {
            unfused_us += s.us;
            unfused_calls += s.calls;
        }
        if (k <= ATTN_PROFILE_REDUCE) {
            original_us += s.us;
            original_calls += s.calls;
        }
        if (k >= ATTN_PROFILE_FFN_UP && k <= ATTN_PROFILE_FFN_SWIGLU) {
            ffn_us += s.us;
            ffn_calls += s.calls;
        }
        if (k >= ATTN_PROFILE_FFN_UP && k <= ATTN_PROFILE_FFN_DOWN) {
            ffn_mm_us += s.us;
            ffn_mm_calls += s.calls;
        }
        all_us += s.us;
        all_calls += s.calls;
    }
    if (unfused_calls) {
        attn_profile_print_row("Unfused_Q_FA_Wo", unfused_calls, unfused_us, tokens, wall_ns);
    }
    // Retain the old subtotal for direct comparison with older logs.
    if (original_calls) {
        attn_profile_print_row("All_listed_ops", original_calls, original_us, tokens, wall_ns);
    }
    if (ffn_mm_calls) {
        attn_profile_print_row("FFN_matmul_total", ffn_mm_calls, ffn_mm_us, tokens, wall_ns);
    }
    if (ffn_calls) {
        attn_profile_print_row("FFN_linear_glu", ffn_calls, ffn_us, tokens, wall_ns);
    }
    if (all_calls) {
        attn_profile_print_row("All_profiled_CPU", all_calls, all_us, tokens, wall_ns);
        fprintf(stderr, "ATTN_PROFILE wall_unattributed_ms=%.3f\n",
                (double)wall_ns/1.0e6 - (double)all_us/1000.0);
    } else {
        fprintf(stderr, "ATTN_PROFILE WARNING: no CPU operators measured\n");
    }
    if (attn_profile_shape.calls) {
        fprintf(stderr, "ATTN_PROFILE history_extent calls=%" PRIu64
                " min_cols=%" PRIu64 " max_cols=%" PRIu64 " mean_cols=%.2f"
                " min_queries=%" PRIu64 " max_queries=%" PRIu64 "\n",
                attn_profile_shape.calls, attn_profile_shape.min_cols, attn_profile_shape.max_cols,
                (double)attn_profile_shape.sum_cols/(double)attn_profile_shape.calls,
                attn_profile_shape.min_queries, attn_profile_shape.max_queries);
    }
    // Fixed Llama workload should have one Q, FA, Wo per unfused layer or
    // one fused prefill (with prep and reduce). Detect missing/mixed paths.
    const uint64_t q = attn_profile_samples[ATTN_PROFILE_Q].calls;
    const uint64_t a = attn_profile_samples[ATTN_PROFILE_FA].calls;
    const uint64_t o = attn_profile_samples[ATTN_PROFILE_WO].calls;
    const uint64_t f = attn_profile_samples[ATTN_PROFILE_FUSED].calls;
    if (q != a || a != o || (f && (q || a || o)) ||
            (f && (f != attn_profile_samples[ATTN_PROFILE_PREPARE].calls ||
                   f != attn_profile_samples[ATTN_PROFILE_REDUCE].calls))) {
        fprintf(stderr, "ATTN_PROFILE WARNING: mixed or incomplete operator coverage; inspect call counts\n");
    }
    const uint64_t up   = attn_profile_samples[ATTN_PROFILE_FFN_UP].calls;
    const uint64_t gate = attn_profile_samples[ATTN_PROFILE_FFN_GATE].calls;
    const uint64_t down = attn_profile_samples[ATTN_PROFILE_FFN_DOWN].calls;
    const uint64_t glu  = attn_profile_samples[ATTN_PROFILE_FFN_SWIGLU].calls;
    if ((a + f) && (up != a + f || gate != up || down != up || glu != up)) {
        fprintf(stderr, "ATTN_PROFILE WARNING: dense Llama FFN coverage differs from attention; inspect counts\n");
    }
    fprintf(stderr, "ATTN_PROFILE existing graph barriers included; warmup/depth excluded; total rows overlap\n");
    fprintf(stderr, "ATTN_PROFILE All_listed_ops retains old scope; FFN_linear_glu excludes norm/residual; history extent includes padding\n\n");
}

// Resolved via the CPU backend registry by llama-bench (including dynamic
// CPU backend builds). Not a general-purpose concurrent graph profiler.
void ggml_cpu_attn_profile_control(enum ggml_cpu_attn_profile_action action,
        uint64_t tokens, uint64_t wall_ns) {
    switch (action) {
        case GGML_CPU_ATTN_PROFILE_RESET:
            atomic_store_explicit(&attn_profile_active, false, memory_order_relaxed);
            memset(attn_profile_samples, 0, sizeof(attn_profile_samples));
            memset(&attn_profile_shape, 0, sizeof(attn_profile_shape));
            break;
        case GGML_CPU_ATTN_PROFILE_START:
            atomic_store_explicit(&attn_profile_active, true, memory_order_relaxed);
            break;
        case GGML_CPU_ATTN_PROFILE_PAUSE:
            atomic_store_explicit(&attn_profile_active, false, memory_order_relaxed);
            break;
        case GGML_CPU_ATTN_PROFILE_PRINT:
            GGML_ASSERT(!atomic_load_explicit(&attn_profile_active, memory_order_relaxed));
            attn_profile_print(tokens, wall_ns);
            break;
        default:
            GGML_ABORT("unknown attention profile action");
    }
}
