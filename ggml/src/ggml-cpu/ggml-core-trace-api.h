#pragma once

// Internal CPU-backend tracing hooks, shared by C and C++ (no public API).
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum ggml_k3_job_kind { GGML_K3_RUN = 1, GGML_K3_STORE, GGML_K3_MERGE, GGML_K3_PLAN };
enum ggml_k3_job_mode { GGML_K3_STATIC = 1, GGML_K3_DYNAMIC, GGML_K3_BALANCED, GGML_K3_SPLIT };
struct ggml_k3_job_event {
    int kind, mode;
    int64_t job, stream, kv, qlo, qhi, lo, hi, part, parts;
    int64_t packed_blocks, calls1, calls2;
    int64_t begin, end;
};

// Only the currently executing traced operator's worker can emit events.
bool ggml_k3_trace_jobs_enabled(void);
void ggml_k3_trace_job_record(const struct ggml_k3_job_event * event);
#ifdef __cplusplus
}
#endif
