#pragma once

// Optional benchmark-only instrumentation. No phase barrier: each worker
// executes its own Q -> attention -> Wo sequence, just as in fusion_prefill.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>

namespace fusion_profile {

inline int64_t depth() {
    static const int64_t value = []() -> int64_t {
        const char * s = std::getenv("LLAMA_FUSION_PROFILE_DEPTH");
        if (!s || !*s) return -1;
        char * end = nullptr;
        const auto d = std::strtoll(s, &end, 10);
        if (end == s || *end || d < 0 || d > std::numeric_limits<int>::max()) {
            std::fprintf(stderr, "Invalid LLAMA_FUSION_PROFILE_DEPTH\n");
            std::abort();
        }
        return d;
    }();
    return value;
}

inline uint64_t now_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct worker_sample {
    uint64_t begin = 0, end = 0;
    std::array<uint64_t, 3> ns{};
};

// Geometry group, macro T, graph tokens, actual padded history, workers.
using key = std::tuple<int, int, int64_t, int64_t, int>;
struct pending {
    key k{};
    unsigned seen = 0;
    std::array<worker_sample, 8> workers{};
};
struct totals {
    uint64_t layers = 0, critical = 0, span = 0;
    std::array<uint64_t, 3> phase_max{}, phase_sum{};
};

class collector {
    std::mutex mutex;
    std::map<const void *, pending> in_flight;
    std::map<key, totals> rows;
public:
    void add(const void * node, const key & k, int ith, const worker_sample & sample) {
        const int nth = std::get<4>(k);
        if (nth < 1 || nth > 8 || ith < 0 || ith >= nth) std::abort();
        // Lock only after the worker's measured computation has finished.
        std::lock_guard<std::mutex> guard(mutex);
        auto & p = in_flight[node];
        if (!p.seen) p.k = k;
        const unsigned bit = 1u << ith;
        if (p.k != k || (p.seen & bit)) std::abort();
        p.seen |= bit;
        p.workers[ith] = sample;
        if (p.seen != (1u << nth) - 1) return;

        std::array<uint64_t, 3> maxima{}, sums{};
        uint64_t first = p.workers[0].begin, last = p.workers[0].end, critical = 0;
        for (int w = 0; w < nth; ++w) {
            const auto & s = p.workers[w];
            first = std::min(first, s.begin);
            last = std::max(last, s.end);
            uint64_t total = 0;
            for (int phase = 0; phase < 3; ++phase) {
                maxima[phase] = std::max(maxima[phase], s.ns[phase]);
                sums[phase] += s.ns[phase];
                total += s.ns[phase];
            }
            critical = std::max(critical, total);
        }
        auto & r = rows[k];
        ++r.layers;
        r.critical += critical;
        r.span += last - first;
        for (int phase = 0; phase < 3; ++phase) {
            r.phase_max[phase] += maxima[phase];
            r.phase_sum[phase] += sums[phase];
        }
        in_flight.erase(node);
    }

    ~collector() {
        // The benchmark joins its workers before normal process exit.
        // One compact machine-readable row per group/history/graph shape.
        if (!in_flight.empty()) {
            std::fprintf(stderr, "FUSION_PROFILE_ERROR incomplete worker samples\n");
            return;
        }
        const char * path = std::getenv("LLAMA_FUSION_PROFILE_FILE");
        std::FILE * out = path && *path ? std::fopen(path, "w") : stderr;
        if (!out) {
            std::fprintf(stderr, "FUSION_PROFILE_ERROR cannot open report file\n");
            return;
        }
        for (const auto & item : rows) {
            const auto & k = item.first;
            const auto & r = item.second;
            const int group = std::get<0>(k), T = std::get<1>(k), nth = std::get<4>(k);
            const auto nt = std::get<2>(k), history = std::get<3>(k);
            const double denom = double(r.layers) * double(nt) * 1000.0;
            std::fprintf(out,
                "FUSION_PROFILE {\"group\":%d,\"T\":%d,\"history\":%lld,"
                "\"graph_tokens\":%lld,\"workers\":%d,\"layer_calls\":%llu,"
                "\"phase_max_us_per_token_layer\":[%.6f,%.6f,%.6f],"
                "\"phase_mean_us_per_token_layer\":[%.6f,%.6f,%.6f],"
                "\"critical_us_per_token_layer\":%.6f,\"span_us_per_token_layer\":%.6f}\n",
                group, T, (long long) history, (long long) nt, nth, (unsigned long long) r.layers,
                r.phase_max[0] / denom, r.phase_max[1] / denom, r.phase_max[2] / denom,
                r.phase_sum[0] / (denom * nth), r.phase_sum[1] / (denom * nth),
                r.phase_sum[2] / (denom * nth), r.critical / denom, r.span / denom);
        }
        if (out != stderr && std::fclose(out) != 0) {
            std::fprintf(stderr, "FUSION_PROFILE_ERROR failed to close report file\n");
        }
    }
};

inline void record(const void * node, const key & k, int ith, const worker_sample & s) {
    static collector c;
    c.add(node, k, ith, s);
}

} // namespace fusion_profile
