// Opt-in CPU execution trace for the K3 serving experiment.
// Included by ggml-cpu.c after its system headers. All times are monotonic us.
// No output or allocation is performed inside a timed operator or barrier.
#pragma once

#include "ggml-core-trace-api.h"

struct k3_trace_inner_event {
    int node, ordinal;
    int64_t begin, end;
};

struct k3_trace_job_record {
    int node;
    struct ggml_k3_job_event event;
};

struct k3_trace_node {
    int64_t begin, compute_end, barrier_begin, barrier_end, inner_us;
    int node, fused, inner_count;
};

struct k3_trace_worker {
    int cpu_begin, cpu_end, affinity_begin, affinity_end, count;
    int64_t enter, tail_begin, tail_end;
    // Each worker owns its own preallocated event slices. No shared counter.
    int detail_cap, n_inner, dropped_inner, n_jobs, dropped_jobs;
    struct k3_trace_inner_event * inner_events;
    struct k3_trace_job_record * job_events;
};

struct k3_trace_graph {
    int64_t id, start;
    int stride, capacity;
    struct k3_trace_worker * workers;
    struct k3_trace_node * records;
    struct k3_trace_inner_event * inner_events;
    struct k3_trace_job_record * job_events;
};

#if defined(_MSC_VER)
static __declspec(thread) struct k3_trace_node * k3_trace_inner;
static __declspec(thread) struct k3_trace_worker * k3_trace_detail;
#else
static _Thread_local struct k3_trace_node * k3_trace_inner;
static _Thread_local struct k3_trace_worker * k3_trace_detail;
#endif

// All hooks are called from the worker running the operator. They never
// allocate or acquire a logging lock. Aggregate counters remain authoritative
// even when a detail buffer is disabled or fills up.
static void k3_trace_record_inner(const struct k3_trace_node * r, int64_t begin, int64_t end) {
    struct k3_trace_worker * w = k3_trace_detail;
    if (!w || !w->inner_events) return;
    if (w->n_inner == w->detail_cap) {
        ++w->dropped_inner;
        return;
    }
    struct k3_trace_inner_event * e = &w->inner_events[w->n_inner++];
    e->node = r->node;
    e->ordinal = r->inner_count;
    e->begin = begin;
    e->end = end;
}

bool ggml_k3_trace_jobs_enabled(void) {
    return k3_trace_inner && k3_trace_detail && k3_trace_detail->job_events;
}

void ggml_k3_trace_job_record(const struct ggml_k3_job_event * event) {
    if (!ggml_k3_trace_jobs_enabled()) return;
    struct k3_trace_worker * w = k3_trace_detail;
    if (w->n_jobs == w->detail_cap) {
        ++w->dropped_jobs;
        return;
    }
    struct k3_trace_job_record * r = &w->job_events[w->n_jobs++];
    r->node = k3_trace_inner->node;
    r->event = *event;
}

// Deliberately only enable this tracer on the Linux/glibc target.
static bool k3_trace_enabled(void) {
#if defined(__gnu_linux__)
    const char * value = getenv("GGML_CORE_TRACE");
    return value && strcmp(value, "1") == 0;
#else
    return false;
#endif
}

static void k3_trace_cpu(int * cpu, int * affinity) {
    *cpu = -1;
    *affinity = -1;
#if defined(__gnu_linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    *cpu = sched_getcpu();
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        *affinity = CPU_COUNT(&set);
    }
#endif
}

static struct k3_trace_graph * k3_trace_create(int nth, int nodes) {
    if (!k3_trace_enabled() || nth <= 0 || nodes <= 0) {
        return NULL;
    }
    // IDs count all graphs, including those skipped by sampling.
    static atomic_int next_id = 0;
    const int64_t id = (int64_t) atomic_fetch_add_explicit(&next_id, 1, memory_order_relaxed) + 1;
    const char * every_env = getenv("GGML_CORE_TRACE_EVERY");
    const long every = every_env ? strtol(every_env, NULL, 10) : 1;
    if (every > 1 && (id - 1) % every != 0) {
        return NULL;
    }
    const char * skip_env = getenv("GGML_CORE_TRACE_SKIP");
    const long skip = skip_env ? strtol(skip_env, NULL, 10) : 0;
    if (id <= skip) {
        return NULL;
    }
    if ((size_t) nth > SIZE_MAX / sizeof(struct k3_trace_node) / (size_t) nodes) {
        return NULL;
    }
    struct k3_trace_graph * g = calloc(1, sizeof(*g));
    if (g) {
        g->workers = calloc((size_t) nth, sizeof(*g->workers));
        g->records = calloc((size_t) nth * (size_t) nodes, sizeof(*g->records));
        if (!g->workers || !g->records) {
            free(g->workers);
            free(g->records);
            free(g);
            g = NULL;
        }
    }
    if (!g) {
        fprintf(stderr, "K3TRACE DROP %" PRId64 " allocation\n", id);
        return NULL;
    }
    // Bound storage per worker/graph; malloc avoids clearing unused events.
    // Allocation failure degrades only the corresponding detail category.
    const char * cap_env = getenv("GGML_CORE_TRACE_DETAIL_CAP");
    long cap = cap_env ? strtol(cap_env, NULL, 10) : 4096;
    if (cap < 1 || cap > 65536) cap = 4096;
    const char * inner_env = getenv("GGML_CORE_TRACE_INNER");
    const char * jobs_env = getenv("GGML_CORE_TRACE_JOBS");
    if ((size_t) nth <= SIZE_MAX / (size_t) cap / sizeof(*g->inner_events) &&
            (!inner_env || strcmp(inner_env, "0") != 0)) {
        g->inner_events = malloc((size_t) nth * (size_t) cap * sizeof(*g->inner_events));
    }
    if ((size_t) nth <= SIZE_MAX / (size_t) cap / sizeof(*g->job_events) &&
            (!jobs_env || strcmp(jobs_env, "0") != 0)) {
        g->job_events = malloc((size_t) nth * (size_t) cap * sizeof(*g->job_events));
    }
    for (int i = 0; i < nth; ++i) {
        struct k3_trace_worker * w = &g->workers[i];
        w->detail_cap = (int) cap;
        if (g->inner_events) w->inner_events = g->inner_events + (size_t) i * (size_t) cap;
        if (g->job_events) w->job_events = g->job_events + (size_t) i * (size_t) cap;
    }
    g->id = id;
    g->stride = nodes;
    g->capacity = nth;
    g->start = ggml_time_us();
    return g;
}

// Names have no whitespace in the line protocol; a missing name is '-'.
static void k3_trace_name(FILE * f, const char * name) {
    if (!name || !*name) {
        fputc('-', f);
        return;
    }
    for (; *name; ++name) {
        const unsigned char c = (unsigned char) *name;
        fputc(c >= 33 && c <= 126 ? c : '_', f);
    }
}

// Called by the graph owner only, after workers publish their trace records.
// Format in a memory stream and issue one bulk stderr write per graph.
static void k3_trace_dump(struct k3_trace_graph * g, const struct ggml_cgraph * graph, int nth, int status) {
    if (!g) {
        return;
    }
#if defined(__gnu_linux__)
    const int64_t end = ggml_time_us();
    char * buf = NULL;
    size_t bytes = 0;
    FILE * f = open_memstream(&buf, &bytes);
    if (f) {
        fprintf(f, "K3TRACE G %" PRId64 " %" PRId64 " %" PRId64 " %d %d %d\n",
                g->id, g->start, end, nth, graph->n_nodes, status);
        // Worker 0 describes the executed nodes, including fused-node skips.
        const struct k3_trace_worker * w0 = &g->workers[0];
        for (int i = 0; i < w0->count; ++i) {
            const struct k3_trace_node * r = &g->records[i];
            const struct ggml_tensor * t = graph->nodes[r->node];
            fprintf(f, "K3TRACE N %" PRId64 " %d %d %s ", g->id, r->node, r->fused, ggml_op_name(t->op));
            k3_trace_name(f, t->name);
            fputc(' ', f);
            k3_trace_name(f, t->src[0] ? t->src[0]->name : NULL);
            fprintf(f, " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "\n",
                    t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                    t->op == GGML_OP_FLASH_ATTN_EXT && t->src[1] ? t->src[1]->ne[1] : (int64_t) -1);
        }
        for (int ith = 0; ith < nth; ++ith) {
            const struct k3_trace_worker * w = &g->workers[ith];
            const struct k3_trace_node * rs = g->records + (size_t) ith * g->stride;
            fprintf(f, "K3TRACE W %" PRId64 " %d %d %d %d %d %" PRId64 " %" PRId64 " %" PRId64 " %d",
                    g->id, ith, w->cpu_begin, w->cpu_end, w->affinity_begin, w->affinity_end,
                    w->enter - g->start, w->tail_begin - g->start, w->tail_end - g->start, w->count);
            for (int i = 0; i < w->count; ++i) {
                const struct k3_trace_node * r = &rs[i];
                fprintf(f, " %d,%d,%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%d",
                        r->node, r->fused, r->begin - g->start, r->compute_end - g->start,
                        r->barrier_begin - g->start, r->barrier_end - g->start, r->inner_us, r->inner_count);
            }
            fputc('\n', f);
            // X declares detail coverage (including explicit overflow counts).
            fprintf(f, "K3TRACE X %" PRId64 " %d %d %d %d %d %d %d\n", g->id, ith,
                    w->inner_events != NULL, w->n_inner, w->dropped_inner,
                    w->job_events != NULL, w->n_jobs, w->dropped_jobs);
            for (int i = 0; i < w->n_inner; ++i) {
                const struct k3_trace_inner_event * e = &w->inner_events[i];
                fprintf(f, "K3TRACE I %" PRId64 " %d %d %d %" PRId64 " %" PRId64 "\n",
                        g->id, ith, e->node, e->ordinal, e->begin-g->start, e->end-g->start);
            }
            for (int i = 0; i < w->n_jobs; ++i) {
                const struct k3_trace_job_record * r = &w->job_events[i];
                const struct ggml_k3_job_event * e = &r->event;
                fprintf(f, "K3TRACE J %" PRId64 " %d %d %d %d"
                        " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64
                        " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64
                        " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "\n",
                        g->id, ith, r->node, e->kind, e->mode,
                        e->job, e->stream, e->kv, e->qlo, e->qhi, e->lo, e->hi, e->part, e->parts,
                        e->packed_blocks, e->calls1, e->calls2, e->begin-g->start, e->end-g->start);
            }
        }
        fprintf(f, "K3TRACE Z %" PRId64 "\n", g->id);
        if (fclose(f) == 0 && buf) {
            // fwrite holds the stream lock; no worker logs in the timed region.
            (void) fwrite(buf, 1, bytes, stderr);
        } else {
            fprintf(stderr, "K3TRACE DROP %" PRId64 " formatting\n", g->id);
        }
        free(buf);
    } else {
        fprintf(stderr, "K3TRACE DROP %" PRId64 " memstream\n", g->id);
    }
#else
    (void) graph;
    (void) nth;
    (void) status;
#endif
    free(g->inner_events);
    free(g->job_events);
    free(g->workers);
    free(g->records);
    free(g);
}
