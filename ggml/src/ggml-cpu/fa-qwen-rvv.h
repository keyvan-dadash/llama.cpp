#pragma once

// Fixed Qwen2.5-Coder-1.5B geometry, extracted from the FusionGen T16
// 2T x 6H, BK64, PV64 plan. 1T is a compile-time specialization.
// Included after fa-generated-rvv.h; share its exp_neg and softmax_64.
// The only data-layout adaptation is a temporary KCOL64 block and a
// parameterized V row stride. No fused projections or persistent cache.
#if defined(__riscv_v) && defined(__riscv_zvfh)
#include <new>
#include "ggml-core-trace-api.h"
namespace ggml_fa_qwen {
using ggml_fa_generated::exp_neg;
using ggml_fa_generated::softmax_64;
constexpr int D = GGML_FA_QWEN_D, H = GGML_FA_QWEN_HS;
constexpr int BK = GGML_FA_QWEN_BK, T = GGML_FA_QWEN_T;

static inline uint64_t valid_bits(int len) {
    return len == BK ? ~uint64_t(0) : (uint64_t(1) << len) - 1;
}

// One KV head, one or two query tokens in the SAME stream.
// QK accumulates along history; PV accumulates along 64 features.
// For NT=2 both phases use twelve FP32 m2 accumulators (24 registers).
template<int NT> static __attribute__((noinline)) void attention(
        int len, const _Float16 * kc, const _Float16 * vc, size_t vstride,
        const float *const * mask, uint64_t visible, float scale,
        const _Float16 *const * q, float *const * u, float *const * m, float *const * l) {
    static_assert(NT == 1 || NT == 2, "Qwen query tile");
    alignas(64) float p[NT*H][BK], alpha[NT*H];
    {
        const size_t vl = len;
        auto s0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s4 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s5 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s6 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s7 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s8 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s9 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s10 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto s11 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (int d = 0; d < D; ++d) {
            auto k = __riscv_vle16_v_f16m1(kc + d*BK, vl);
            s0 = __riscv_vfwmacc_vf_f32m2(s0, q[0][d], k, vl);
            s1 = __riscv_vfwmacc_vf_f32m2(s1, q[1][d], k, vl);
            s2 = __riscv_vfwmacc_vf_f32m2(s2, q[2][d], k, vl);
            s3 = __riscv_vfwmacc_vf_f32m2(s3, q[3][d], k, vl);
            s4 = __riscv_vfwmacc_vf_f32m2(s4, q[4][d], k, vl);
            s5 = __riscv_vfwmacc_vf_f32m2(s5, q[5][d], k, vl);
            if constexpr (NT == 2) s6 = __riscv_vfwmacc_vf_f32m2(s6, q[6][d], k, vl);
            if constexpr (NT == 2) s7 = __riscv_vfwmacc_vf_f32m2(s7, q[7][d], k, vl);
            if constexpr (NT == 2) s8 = __riscv_vfwmacc_vf_f32m2(s8, q[8][d], k, vl);
            if constexpr (NT == 2) s9 = __riscv_vfwmacc_vf_f32m2(s9, q[9][d], k, vl);
            if constexpr (NT == 2) s10 = __riscv_vfwmacc_vf_f32m2(s10, q[10][d], k, vl);
            if constexpr (NT == 2) s11 = __riscv_vfwmacc_vf_f32m2(s11, q[11][d], k, vl);
        }
        softmax_64(s0, mask[0], scale, *m[0], *l[0], alpha[0], p[0], vl);
        softmax_64(s1, mask[0], scale, *m[1], *l[1], alpha[1], p[1], vl);
        softmax_64(s2, mask[0], scale, *m[2], *l[2], alpha[2], p[2], vl);
        softmax_64(s3, mask[0], scale, *m[3], *l[3], alpha[3], p[3], vl);
        softmax_64(s4, mask[0], scale, *m[4], *l[4], alpha[4], p[4], vl);
        softmax_64(s5, mask[0], scale, *m[5], *l[5], alpha[5], p[5], vl);
        if constexpr (NT == 2) softmax_64(s6, mask[1], scale, *m[6], *l[6], alpha[6], p[6], vl);
        if constexpr (NT == 2) softmax_64(s7, mask[1], scale, *m[7], *l[7], alpha[7], p[7], vl);
        if constexpr (NT == 2) softmax_64(s8, mask[1], scale, *m[8], *l[8], alpha[8], p[8], vl);
        if constexpr (NT == 2) softmax_64(s9, mask[1], scale, *m[9], *l[9], alpha[9], p[9], vl);
        if constexpr (NT == 2) softmax_64(s10, mask[1], scale, *m[10], *l[10], alpha[10], p[10], vl);
        if constexpr (NT == 2) softmax_64(s11, mask[1], scale, *m[11], *l[11], alpha[11], p[11], vl);
    }
    // Two 64-feature passes, exactly as in the supplied generated plan.
    for (int d = 0; d < D; d += BK) {
        constexpr size_t vl = BK;
        auto u0 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[0] + d, vl), alpha[0], vl);
        auto u1 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[1] + d, vl), alpha[1], vl);
        auto u2 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[2] + d, vl), alpha[2], vl);
        auto u3 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[3] + d, vl), alpha[3], vl);
        auto u4 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[4] + d, vl), alpha[4], vl);
        auto u5 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[5] + d, vl), alpha[5], vl);
        auto u6 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        if constexpr (NT == 2) u6 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[6] + d, vl), alpha[6], vl);
        auto u7 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        if constexpr (NT == 2) u7 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[7] + d, vl), alpha[7], vl);
        auto u8 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        if constexpr (NT == 2) u8 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[8] + d, vl), alpha[8], vl);
        auto u9 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        if constexpr (NT == 2) u9 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[9] + d, vl), alpha[9], vl);
        auto u10 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        if constexpr (NT == 2) u10 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[10] + d, vl), alpha[10], vl);
        auto u11 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        if constexpr (NT == 2) u11 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(u[11] + d, vl), alpha[11], vl);
        for (int j = 0; j < len; ++j) {
            // Avoid touching V entries masked for every query in this tile.
            if (!(visible & (uint64_t(1) << j))) continue;
            auto v = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(vc + size_t(j)*vstride + d, vl), vl);
            u0 = __riscv_vfmacc_vf_f32m2(u0, p[0][j], v, vl);
            u1 = __riscv_vfmacc_vf_f32m2(u1, p[1][j], v, vl);
            u2 = __riscv_vfmacc_vf_f32m2(u2, p[2][j], v, vl);
            u3 = __riscv_vfmacc_vf_f32m2(u3, p[3][j], v, vl);
            u4 = __riscv_vfmacc_vf_f32m2(u4, p[4][j], v, vl);
            u5 = __riscv_vfmacc_vf_f32m2(u5, p[5][j], v, vl);
            if constexpr (NT == 2) u6 = __riscv_vfmacc_vf_f32m2(u6, p[6][j], v, vl);
            if constexpr (NT == 2) u7 = __riscv_vfmacc_vf_f32m2(u7, p[7][j], v, vl);
            if constexpr (NT == 2) u8 = __riscv_vfmacc_vf_f32m2(u8, p[8][j], v, vl);
            if constexpr (NT == 2) u9 = __riscv_vfmacc_vf_f32m2(u9, p[9][j], v, vl);
            if constexpr (NT == 2) u10 = __riscv_vfmacc_vf_f32m2(u10, p[10][j], v, vl);
            if constexpr (NT == 2) u11 = __riscv_vfmacc_vf_f32m2(u11, p[11][j], v, vl);
        }
        __riscv_vse32_v_f32m2(u[0] + d, u0, vl);
        __riscv_vse32_v_f32m2(u[1] + d, u1, vl);
        __riscv_vse32_v_f32m2(u[2] + d, u2, vl);
        __riscv_vse32_v_f32m2(u[3] + d, u3, vl);
        __riscv_vse32_v_f32m2(u[4] + d, u4, vl);
        __riscv_vse32_v_f32m2(u[5] + d, u5, vl);
        if constexpr (NT == 2) __riscv_vse32_v_f32m2(u[6] + d, u6, vl);
        if constexpr (NT == 2) __riscv_vse32_v_f32m2(u[7] + d, u7, vl);
        if constexpr (NT == 2) __riscv_vse32_v_f32m2(u[8] + d, u8, vl);
        if constexpr (NT == 2) __riscv_vse32_v_f32m2(u[9] + d, u9, vl);
        if constexpr (NT == 2) __riscv_vse32_v_f32m2(u[10] + d, u10, vl);
        if constexpr (NT == 2) __riscv_vse32_v_f32m2(u[11] + d, u11, vl);
    }
}

struct Scratch {
    float U[T*H][D], M[T*H], S[T*H];
    _Float16 Q[T*H][D], K[D][BK];
};

// The ordinary tensor stream axis is preserved. Make independent jobs from
// (stream, KV head, contiguous query tile). Split whole history blocks only
// if there are fewer such jobs than workers. Query tiles prefer even sizes.
struct Plan {
    int64_t N, streams, pairs, tiles, jobs;
    int nth;
    Plan(int64_t n, int64_t ns, int threads) : N(n), streams(ns),
        pairs((n+1)/2), tiles(std::max((pairs+T/2-1)/(T/2),
            std::min(pairs, (threads+2*ns-1)/(2*ns)))), jobs(2*ns*tiles), nth(threads) {}

    int parts(int64_t job) const { return nth/jobs + (job < nth%jobs); }
    int first(int64_t job) const { return job*(nth/jobs) + std::min<int64_t>(job, nth%jobs); }
    int64_t stream(int64_t job) const { return job/(2*tiles); }
    int64_t kv(int64_t job) const { return (job/tiles)%2; }
    int64_t qlo(int64_t job) const { return 2*(pairs*(job%tiles)/tiles); }
    int64_t qhi(int64_t job) const { return std::min(N, 2*(pairs*(job%tiles+1)/tiles)); }
};

// Local to the operator's worker; the C tracer owns the bounded event buffer.
// Time intervals are nested inside the existing operator entry/exit stamps.
struct JobTrace {
    bool active;
    ggml_k3_job_event event;
    JobTrace(const Plan & plan, int kind, int mode, int64_t job, int64_t lo, int64_t hi,
            int part = 0, int parts = 1) : active(ggml_k3_trace_jobs_enabled()) {
        if (!active) return;
        event = {};
        event.kind = kind; event.mode = mode; event.job = job;
        event.stream = job >= 0 ? plan.stream(job) : -1;
        event.kv = job >= 0 ? plan.kv(job) : -1;
        event.qlo = job >= 0 ? plan.qlo(job) : -1;
        event.qhi = job >= 0 ? plan.qhi(job) : -1;
        event.lo = lo; event.hi = hi; event.part = part; event.parts = parts;
        if (kind != GGML_K3_RUN) event.packed_blocks = event.calls1 = event.calls2 = -1;
        event.begin = ggml_time_us();
    }
    ~JobTrace() {
        if (active) {
            event.end = ggml_time_us();
            ggml_k3_trace_job_record(&event);
        }
    }
    JobTrace(const JobTrace &) = delete;
    JobTrace & operator=(const JobTrace &) = delete;
};

static inline Scratch & scratch(const ggml_compute_params * params, int worker) {
    return *reinterpret_cast<Scratch *>(static_cast<char *>(params->wdata) + worker*ggml_fa_qwen_stride());
}

static inline const char * address(const ggml_tensor * x, int64_t t, int64_t h, int64_t stream) {
    return static_cast<const char *>(x->data) + t*x->nb[1] + h*x->nb[2] + stream*x->nb[3];
}

static inline float * output(ggml_tensor * dst, int64_t t, int64_t h, int64_t stream) {
    return reinterpret_cast<float *>(static_cast<char *>(dst->data) + h*dst->nb[1] + t*dst->nb[2] + stream*dst->nb[3]);
}

// Return a bitset of visible positions and convert the additive FP16 mask.
// This also permits skipping padding and blocks invisible to a unified-KV
// query. In particular two independent requests do not need to share a KV row.
static inline uint64_t load_mask(const ggml_tensor * mask, int64_t stream, int64_t t,
        int64_t ic, int len, float * m32) {
    if (!mask) return valid_bits(len);
    const auto * src = reinterpret_cast<const _Float16 *>(address(mask, t, 0, stream%mask->ne[3])) + ic;
    auto m = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(src, len), len);
    __riscv_vse32_v_f32m2(m32, m, len);
    uint64_t bits = 0;
    __riscv_vsm_v_b16(reinterpret_cast<uint8_t *>(&bits), __riscv_vmfne_vf_f32m2_b16(m, -INFINITY, len), len);
    return bits & valid_bits(len);
}

static void run_job(const ggml_tensor * dst, const Plan & plan, int64_t job,
        int64_t begin, int64_t end, float scale, Scratch & s, int mode, int part = 0, int nparts = 1) {
    JobTrace trace(plan, GGML_K3_RUN, mode, job, begin, end, part, nparts);
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const int64_t stream = plan.stream(job), kh = plan.kv(job), h0 = kh*H, t0 = plan.qlo(job);
    const int nt = plan.qhi(job) - t0;
    GGML_ASSERT(nt > 0 && nt <= T);
    for (int t = 0; t < nt; ++t) for (int h = 0; h < H; ++h) {
        const int r = t*H + h;
        const auto * src = reinterpret_cast<const float *>(address(q, t0+t, h0+h, stream));
        __riscv_vse16_v_f16m2(s.Q[r], __riscv_vfncvt_f_f_w_f16m2(__riscv_vle32_v_f32m4(src, D), D), D);
        s.M[r] = -INFINITY;
        s.S[r] = 0.0f;
        memset(s.U[r], 0, sizeof(s.U[r]));
    }
    // History-major inside each job: pack one K block and reuse it across
    // every active query pair in the tile. V is read from the ordinary cache.
    for (int64_t ic = begin; ic < end; ic += BK) {
        const int len = std::min<int64_t>(BK, end-ic);
        bool packed = false;
        for (int t = 0; t < nt; t += 2) {
            alignas(64) float m32[2][BK];
            const float * masks[2] = {};
            const _Float16 * qp[2*H] = {};
            float * up[2*H] = {}, * mp[2*H] = {}, * sp[2*H] = {};
            int active = 0;
            uint64_t visible = 0;
            for (int a = 0; a < 2 && t+a < nt; ++a) {
                const uint64_t bits = load_mask(mask, stream, t0+t+a, ic, len, m32[active]);
                if (!bits) continue;
                visible |= bits;
                masks[active] = mask ? m32[active] : nullptr;
                for (int h = 0; h < H; ++h) {
                    const int r = (t+a)*H + h, j = active*H + h;
                    qp[j] = s.Q[r]; up[j] = s.U[r]; mp[j] = s.M+r; sp[j] = s.S+r;
                }
                ++active;
            }
            if (!active) continue;
            if (!packed) {
                const auto * src = reinterpret_cast<const _Float16 *>(address(k, ic, kh, stream));
                for (int d = 0; d < D; ++d) {
                    __riscv_vse16_v_f16m1(s.K[d], __riscv_vlse16_v_f16m1(src+d, k->nb[1], len), len);
                }
                packed = true;
                if (trace.active) ++trace.event.packed_blocks;
            }
            if (trace.active) {
                if (active == 2) ++trace.event.calls2;
                else             ++trace.event.calls1;
            }
            const auto * vc = reinterpret_cast<const _Float16 *>(address(v, ic, kh, stream));
            if (active == 2) attention<2>(len, s.K[0], vc, v->nb[1]/sizeof(_Float16), masks, visible, scale, qp, up, mp, sp);
            else             attention<1>(len, s.K[0], vc, v->nb[1]/sizeof(_Float16), masks, visible, scale, qp, up, mp, sp);
        }
    }
}

static inline void store_job(ggml_tensor * dst, const Plan & plan, int64_t job, const Scratch & s, int mode) {
    JobTrace trace(plan, GGML_K3_STORE, mode, job, -1, -1);
    const int64_t t0 = plan.qlo(job), h0 = plan.kv(job)*H, stream = plan.stream(job);
    const int nr = (plan.qhi(job)-t0)*H;
    for (int r = 0; r < nr; ++r) {
        const float inv = s.S[r] > 0.0f ? 1.0f/s.S[r] : 0.0f;
        __riscv_vse32_v_f32m4(output(dst, t0+r/H, h0+r%H, stream),
            __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(s.U[r], D), inv, D), D);
    }
}

// Stable merge of the unnormalized FP32 states. All partitions are written
// before any merge; each output row is written by exactly one worker.
static void merge_job(const ggml_compute_params * params, ggml_tensor * dst, const Plan & plan,
        int64_t job, int part, int nparts) {
    JobTrace trace(plan, GGML_K3_MERGE, GGML_K3_SPLIT, job, -1, -1, part, nparts);
    const int first = plan.first(job);
    const int64_t t0 = plan.qlo(job), h0 = plan.kv(job)*H, stream = plan.stream(job);
    const int nr = (plan.qhi(job)-t0)*H;
    for (int r = part; r < nr; r += nparts) {
        float m = -INFINITY, l = 0.0f;
        for (int p = 0; p < nparts; ++p) {
            const auto & s = scratch(params, first+p);
            if (s.S[r] > 0.0f) m = std::max(m, s.M[r]);
        }
        auto u = __riscv_vfmv_v_f_f32m4(0.0f, D);
        for (int p = 0; p < nparts; ++p) {
            const auto & s = scratch(params, first+p);
            if (s.S[r] <= 0.0f) continue;
            const float w = exp_neg(s.M[r]-m);
            l += w*s.S[r];
            u = __riscv_vfmacc_vf_f32m4(u, w, __riscv_vle32_v_f32m4(s.U[r], D), D);
        }
        __riscv_vse32_v_f32m4(output(dst, t0+r/H, h0+r%H, stream),
            __riscv_vfmul_vf_f32m4(u, l > 0.0f ? 1.0f/l : 0.0f, D), D);
    }
}
// Opt-in A/B policies. Static is the original baseline. Dynamic uses the
// native GGML chunk counter for independent jobs; balanced changes only
// multi-stream one-query decode, preserving the original prefill schedule.
enum class JobSchedule { STATIC, DYNAMIC, BALANCED };
static inline JobSchedule job_schedule() {
    static const JobSchedule mode = []() {
        const char * env = getenv("GGML_FA_QWEN_SCHED");
        if (!env || strcmp(env, "static") == 0) return JobSchedule::STATIC;
        if (strcmp(env, "dynamic") == 0) return JobSchedule::DYNAMIC;
        if (strcmp(env, "balanced") == 0) return JobSchedule::BALANCED;
        GGML_ABORT("invalid GGML_FA_QWEN_SCHED: %s (expected static, dynamic, balanced)", env);
    }();
    return mode;
}

static inline const char * job_schedule_name() {
    switch (job_schedule()) {
        case JobSchedule::STATIC:   return "static";
        case JobSchedule::DYNAMIC:  return "dynamic";
        case JobSchedule::BALANCED: return "balanced";
    }
    GGML_ABORT("invalid Qwen job schedule");
}

// Count blocks that actually run QK/PV, not the padded K tensor extent.
// Same visibility predicate as load_mask(). For N == 1 the two KV heads
// of a stream have the same mask; scan once and reuse the estimate.
static int64_t decode_visible_blocks(const ggml_tensor * mask, int64_t stream, int64_t L) {
    if (!mask) return (L+BK-1)/BK;
    const auto * row = reinterpret_cast<const _Float16 *>(address(mask, 0, 0, stream%mask->ne[3]));
    int64_t blocks = 0;
    for (int64_t ic = 0; ic < L; ic += BK) {
        const size_t vl = std::min<int64_t>(BK, L-ic);
        const auto m = __riscv_vle16_v_f16m1(row+ic, vl);
        blocks += __riscv_vfirst_m_b16(__riscv_vmfne_vf_f16m1_b16(m, (_Float16) -INFINITY, vl), vl) >= 0;
    }
    return blocks;
}

// Longest-processing-time first (LPT): deterministic ties by job id and
// then worker id. Cost is a block-count heuristic, not a measured time.
static void assign_decode_jobs(ggml_fa_qwen_decode_job * jobs, int64_t n, int nth) {
    std::sort(jobs, jobs+n, [](const ggml_fa_qwen_decode_job & a, const ggml_fa_qwen_decode_job & b) {
        return a.cost != b.cost ? a.cost > b.cost : a.id < b.id;
    });
    int64_t load[8] = {};
    for (int64_t i = 0; i < n; ++i) {
        int worker = 0;
        for (int w = 1; w < nth; ++w) {
            if (load[w] < load[worker]) worker = w;
        }
        jobs[i].worker = worker;
        load[worker] += jobs[i].cost;
    }
}

static void run_balanced_decode(const ggml_compute_params * params, ggml_tensor * dst,
        const Plan & plan, int64_t L, float scale, Scratch & s) {
    GGML_ASSERT(plan.N == 1 && plan.tiles == 1 && plan.jobs > params->nth && params->nth <= 8);
    auto * jobs = reinterpret_cast<ggml_fa_qwen_decode_job *>(
        static_cast<char *>(params->wdata) + ggml_fa_qwen_stride()*params->nth);
    if (params->ith == 0) {
        JobTrace trace(plan, GGML_K3_PLAN, GGML_K3_BALANCED, -1, -1, -1);
        const auto * mask = dst->src[3];
        for (int64_t stream = 0; stream < plan.streams; ++stream) {
            // Include a small fixed cost so entirely masked jobs still count.
            const int64_t cost = 1 + decode_visible_blocks(mask, stream, L);
            for (int kv = 0; kv < 2; ++kv) {
                const int64_t j = 2*stream+kv;
                new (jobs+j) ggml_fa_qwen_decode_job{j, cost, 0};
            }
        }
        assign_decode_jobs(jobs, plan.jobs, params->nth);
    }
    // Publish the shared, read-only schedule before any worker consumes it.
    ggml_barrier(params->threadpool);
    for (int64_t i = 0; i < plan.jobs; ++i) {
        if (jobs[i].worker != params->ith) continue;
        const int64_t j = jobs[i].id;
        run_job(dst, plan, j, 0, L, scale, s, GGML_K3_BALANCED);
        store_job(dst, plan, j, s, GGML_K3_BALANCED);
    }
}

} // namespace ggml_fa_qwen

static void ggml_compute_forward_flash_attn_ext_qwen(
        const ggml_compute_params * params, ggml_tensor * dst) {
    using namespace ggml_fa_qwen;
    static_assert(sizeof(_Float16) == sizeof(ggml_fp16_t), "FP16 storage");
    GGML_ASSERT(params->wdata && ggml_fa_qwen_stride() >= sizeof(Scratch) &&
                params->wsize >= ggml_fa_qwen_workspace(dst, params->nth));
    const Plan plan(dst->src[0]->ne[1], dst->src[0]->ne[3], params->nth);
    const int64_t L = dst->src[1]->ne[1];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    auto & s = scratch(params, params->ith);
    if (plan.jobs >= params->nth) {
        const auto mode = job_schedule();
        if (params->nth > 1 && plan.jobs > params->nth) {
            if (mode == JobSchedule::BALANCED && plan.N == 1) {
                run_balanced_decode(params, dst, plan, L, scale, s);
                return;
            }
            if (mode == JobSchedule::DYNAMIC) {
                // Match GGML's native dynamic chunk-distribution protocol.
                GGML_ASSERT(plan.jobs <= INT32_MAX-params->nth);
                if (params->ith == 0) ggml_threadpool_chunk_set(params->threadpool, params->nth);
                ggml_barrier(params->threadpool);
                for (int64_t j = params->ith; j < plan.jobs;
                        j = ggml_threadpool_chunk_add(params->threadpool, 1)) {
                    run_job(dst, plan, j, 0, L, scale, s, GGML_K3_DYNAMIC);
                    store_job(dst, plan, j, s, GGML_K3_DYNAMIC);
                }
                return;
            }
        }
        for (int64_t j = params->ith; j < plan.jobs; j += params->nth) {
            run_job(dst, plan, j, 0, L, scale, s, GGML_K3_STATIC);
            store_job(dst, plan, j, s, GGML_K3_STATIC);
        }
        return;
    }
    // Low-query-count decode: distribute all workers across the independent
    // stream/head jobs, with contiguous history partitions per job.
    int64_t j = 0;
    while (j+1 < plan.jobs && params->ith >= plan.first(j+1)) ++j;
    const int part = params->ith-plan.first(j), nparts = plan.parts(j);
    const int64_t blocks = (L+BK-1)/BK;
    const int64_t lo = std::min(L, BK*(blocks*part/nparts));
    const int64_t hi = std::min(L, BK*(blocks*(part+1)/nparts));
    run_job(dst, plan, j, lo, hi, scale, s, GGML_K3_SPLIT, part, nparts);
    ggml_barrier(params->threadpool);
    merge_job(params, dst, plan, j, part, nparts);
}
#endif
