// Local measurement only. No changes to the GDN recurrence.
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <vector>

namespace gdn_profile_local {
enum Phase { setup, state_in, token_setup, gate, decay, key_delta, state_update, query_output, snapshot, stage_qkv, kq_dot, fused_rows, decay_dots, update_output, transposed_dots, transposed_delta_out, transposed_update, pack_decay, key_transpose, kk, qk, ks0, qs0, solve, output_prepare, output_gemm, output_store, state_prepare, state_gemm, state_out, publish, other, phase_count };
static const char * const phase_names[] = { "setup", "state_in", "token_setup", "gate", "decay", "key_delta", "state_update", "query_output", "snapshot", "stage_qkv", "kq_dot", "fused_rows", "decay_dots", "update_output", "transposed_dots", "transposed_delta_out", "transposed_update", "pack_decay", "key_transpose", "kk", "qk", "ks0", "qs0", "solve", "output_prepare", "output_gemm", "output_store", "state_prepare", "state_gemm", "state_out", "publish", "other" };
inline bool flag(const char * name) {
    const char * s = std::getenv(name);
    return s && std::strcmp(s, "1") == 0;
}
inline bool enabled() {
    static const bool e = flag("GDN_PROFILE");
    return e;
}
inline uint64_t now() {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) std::abort();
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}
struct Key {
    const char * path;
    int64_t d, h, t, b, k, ith, nth, kda, direct;
    bool operator==(const Key & x) const {
        return std::strcmp(path, x.path) == 0 && d == x.d && h == x.h && t == x.t &&
            b == x.b && k == x.k && ith == x.ith && nth == x.nth && kda == x.kda && direct == x.direct;
    }
};
struct Row {
    Key key;
    uint64_t calls = 0, heads = 0, total = 0;
    std::array<uint64_t, phase_count> ns{};
    explicit Row(Key x) : key(x) {}
};
using Worker = std::vector<Row>;
struct Registry { std::mutex mutex; std::vector<Worker *> workers; };
inline Registry & registry();
inline void dump() {
    // Normal benchmark exit after workers have stopped. No timed-region I/O.
    auto & reg = registry();
    for (auto * w : reg.workers) for (const auto & r : *w) {
        const auto & k = r.key;
        std::fprintf(stderr, "GDN_PROFILE path=%s d=%lld h=%lld t=%lld b=%lld k=%lld ith=%lld nth=%lld kda=%lld direct=%lld calls=%llu heads=%llu total_ns=%llu",
            k.path, (long long) k.d, (long long) k.h, (long long) k.t, (long long) k.b,
            (long long) k.k, (long long) k.ith, (long long) k.nth, (long long) k.kda,
            (long long) k.direct, (unsigned long long) r.calls, (unsigned long long) r.heads,
            (unsigned long long) r.total);
        for (int i = 0; i < phase_count; ++i) if (r.ns[i]) {
            std::fprintf(stderr, " %s=%llu", phase_names[i], (unsigned long long) r.ns[i]);
        }
        std::fputc('\n', stderr);
    }
    std::fflush(stderr);
}
inline Registry & registry() {
    // Deliberately keep records alive until process exit, including departed workers.
    static Registry * r = [] { auto * p = new Registry; std::atexit(dump); return p; }();
    return *r;
}
inline Worker & worker() {
    static thread_local Worker * w = [] {
        auto * p = new Worker;
        auto & r = registry();
        std::lock_guard<std::mutex> guard(r.mutex);
        r.workers.push_back(p);
        return p;
    }();
    return *w;
}
struct Scope {
    Key key;
    uint64_t heads, first = 0, last = 0;
    std::array<uint64_t, phase_count> ns{};
    const bool active;
    Scope(Key k, uint64_t n) : key(k), heads(n), active(enabled() && n != 0) {
        if (active) first = last = now();
    }
    inline void mark(Phase p) {
        if (!active) return;
        uint64_t t = now();
        ns[p] += t - last;
        last = t;
    }
    ~Scope() {
        if (!active) return;
        mark(other);
        auto & w = worker();
        Row * out = nullptr;
        for (auto & r : w) if (r.key == key) { out = &r; break; }
        if (!out) { w.emplace_back(key); out = &w.back(); }
        ++out->calls;
        out->heads += heads;
        out->total += last - first;
        for (int i = 0; i < phase_count; ++i) out->ns[i] += ns[i];
    }
};
} // namespace gdn_profile_local
