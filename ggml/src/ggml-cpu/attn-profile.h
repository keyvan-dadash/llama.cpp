#pragma once

// Benchmark-only CPU operator timing. This header is included in ggml-cpu.c
// after its atomic definitions. Only worker 0 writes the counters. The
// controller is called between synchronized, serial llama-bench graphs.
// No new thread barriers, per-worker clock reads or per-node logging.
#include "ggml-cpu.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

// Keep the core Q/FA/Wo and fused prefill measurements separate from the
// surrounding Q RoPE, preparation and final reduction.
enum attn_profile_kind {
    ATTN_PROFILE_NONE = -1,
    ATTN_PROFILE_Q,
    ATTN_PROFILE_FA,
    ATTN_PROFILE_WO,
    ATTN_PROFILE_FUSED,
    ATTN_PROFILE_Q_ROPE,
    ATTN_PROFILE_PREPARE,
    ATTN_PROFILE_REDUCE,
    ATTN_PROFILE_COUNT,
};

static const char * const attn_profile_names[ATTN_PROFILE_COUNT] = {
    "Q_projection", "FlashAttention", "Wo_projection", "Fused_operator",
    "Q_RoPE", "Fused_prepare", "Fused_reduce",
};

struct attn_profile_sample {
    uint64_t calls;
    uint64_t us;
};

static atomic_bool attn_profile_active = false;
static struct attn_profile_sample attn_profile_samples[ATTN_PROFILE_COUNT];

static bool attn_profile_ends_with(const char * name, const char * suffix) {
    const size_t n = strlen(name), s = strlen(suffix);
    return n >= s && strcmp(name+n-s, suffix) == 0;
}

static enum attn_profile_kind attn_profile_classify(const struct ggml_tensor * node) {
    if (node->op == GGML_OP_MUL_MAT && node->src[0]) {
        // Match the source weight, not the result tensor (graph callbacks
        // may rename or reshape the result). Exclude K/V and all FFN GEMMs.
        const char * weight = node->src[0]->name;
        if (attn_profile_ends_with(weight, ".attn_q.weight")) {
            return ATTN_PROFILE_Q;
        }
        if (attn_profile_ends_with(weight, ".attn_output.weight")) {
            return ATTN_PROFILE_WO;
        }
    }
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        return ATTN_PROFILE_FA;
    }
    if (node->op == GGML_OP_ROPE &&
            (strcmp(node->name, "Qcur") == 0 || strncmp(node->name, "Qcur-", 5) == 0)) {
        return ATTN_PROFILE_Q_ROPE;
    }
    if (node->op == GGML_OP_CUSTOM) {
        if (strcmp(node->name, "fusion_generated_partial_y") == 0) {
            return ATTN_PROFILE_FUSED;
        }
        if (strcmp(node->name, "fusion_prepared_x_rope") == 0) {
            return ATTN_PROFILE_PREPARE;
        }
        // The graph builder's cb()/attn_out name can overwrite the reduce
        // node's own name. Its input is still the generated partial-Y node.
        if (node->src[0] && strcmp(node->src[0]->name, "fusion_generated_partial_y") == 0) {
            return ATTN_PROFILE_REDUCE;
        }
    }
    return ATTN_PROFILE_NONE;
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
        all_us += s.us;
        all_calls += s.calls;
    }
    if (unfused_calls) {
        attn_profile_print_row("Unfused_Q_FA_Wo", unfused_calls, unfused_us, tokens, wall_ns);
    }
    if (all_calls) {
        attn_profile_print_row("All_listed_ops", all_calls, all_us, tokens, wall_ns);
    } else {
        fprintf(stderr, "ATTN_PROFILE WARNING: no matching CPU operators measured\n");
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
    fprintf(stderr, "ATTN_PROFILE existing graph barriers included; warmup/depth excluded; total rows overlap\n\n");
}

// Resolved via the CPU backend registry by llama-bench (including dynamic
// CPU backend builds). Not a general-purpose concurrent graph profiler.
void ggml_cpu_attn_profile_control(enum ggml_cpu_attn_profile_action action,
        uint64_t tokens, uint64_t wall_ns) {
    switch (action) {
        case GGML_CPU_ATTN_PROFILE_RESET:
            atomic_store_explicit(&attn_profile_active, false, memory_order_relaxed);
            memset(attn_profile_samples, 0, sizeof(attn_profile_samples));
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
