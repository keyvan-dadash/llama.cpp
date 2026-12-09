#include "llama-attention-plugin.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef LLAMA_FUSION_DLOPEN
#include <dlfcn.h>
#endif

namespace {
void require(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(std::string("Attention plugin: ") + reason);
}

#ifdef LLAMA_FUSION_DLOPEN
void require(bool ok, const std::string & reason) {
    if (!ok) throw std::runtime_error("Attention plugin: " + reason);
}

template<class T> T symbol(void * lib, const char * name) {
    dlerror();
    void * p = dlsym(lib, name);
    const char * err = dlerror();
    require(p && !err, std::string("missing symbol ") + name + (err ? ": " + std::string(err) : ""));
    return reinterpret_cast<T>(p);
}

bool pow2(int32_t n) { return n > 0 && (n & (n-1)) == 0; }

void validate(const fusion_attention_info & g, int mode) {
    // Geometry is model-specific, not Qwen-specific. Keep ABI v1's
    // power-of-two head dimensions and the physical KCOL128 cache contract.
    require(g.struct_size == sizeof(g) && g.hn > 0 && g.hkv > 0 &&
            g.hn % g.hkv == 0 && pow2(g.dq) && pow2(g.dv) && g.kcol == 128,
            "unsupported geometry or metadata size (requires integral GQA, power-of-two Dq/Dv, KCOL128)");
    require(pow2(g.vlen_bits) && g.vlen_bits >= 128 && g.vlen_bits <= 65536 &&
            g.tokens > 0 && g.tokens <= 30 && g.heads > 0 && g.heads <= 30 && g.heads <= g.hn/g.hkv &&
            g.tokens*g.heads <= 30 && (mode != FUSION_ATTENTION_DECODE || g.tokens == 1) &&
            pow2(g.bk) && g.bk <= g.kcol && g.kcol%g.bk == 0 &&
            pow2(g.bv) && g.bv <= g.dv && g.feature_groups > 0 && g.feature_groups <= g.dv/g.bv &&
            (g.history_group == 1 || g.history_group == 2 || g.history_group == 4),
            "invalid kernel tile metadata");
}
#endif

const uint8_t * bytes(const void * p) { return static_cast<const uint8_t *>(p); }
} // namespace

llama_attention_plugin::~llama_attention_plugin() {
#ifdef LLAMA_FUSION_DLOPEN
    if (library) dlclose(library);
#endif
}

std::unique_ptr<llama_attention_plugin> llama_attention_plugin::load(const std::string & path) {
#ifndef LLAMA_FUSION_DLOPEN
    (void) path;
    throw std::runtime_error("Attention plugin: rebuild llama.cpp with -DLLAMA_FUSION=ON on Linux");
#else
    require(!path.empty() && path.front() == '/', "use an absolute path to the attention .so");
    std::unique_ptr<llama_attention_plugin> p(new llama_attention_plugin);
    p->library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!p->library) {
        const char * error = dlerror();
        throw std::runtime_error(std::string("Attention plugin: dlopen: ") + (error ? error : "unknown error"));
    }
    const auto version = symbol<uint32_t (*)()>(p->library, "fusion_attention_abi_version");
    require(version() == FUSION_ATTENTION_ABI_VERSION, "ABI version mismatch");
    const auto describe = symbol<int (*)(int, fusion_attention_info *)>(p->library, "fusion_attention_get_info");
    for (int mode = 0; mode < 2; ++mode) {
        auto & g = p->infos[mode];
        g.struct_size = sizeof(g);
        require(describe(mode, &g) == 0, "get_info failed");
        validate(g, mode);
    }
    const auto & prefill = p->infos[FUSION_ATTENTION_PREFILL];
    const auto & decode = p->infos[FUSION_ATTENTION_DECODE];
    require(prefill.vlen_bits == decode.vlen_bits && prefill.hn == decode.hn &&
            prefill.hkv == decode.hkv && prefill.dq == decode.dq && prefill.dv == decode.dv &&
            prefill.kcol == decode.kcol, "prefill/decode geometry, VLEN or KCOL mismatch");
    p->update = symbol<update_fn>(p->library, "fusion_attention_update");
    return p;
#endif
}

void llama_attention_plugin::execute(const llama_attention_io & io, narrow_fn narrow, widen_fn widen,
        int ith, int nth) const {
    const int mode = io.queries == 1 ? FUSION_ATTENTION_DECODE : FUSION_ATTENTION_PREFILL;
    const auto & g = info(mode);
    require(update && narrow && widen && io.q && io.columns && io.v && io.out &&
            io.queries > 0 && io.history > 0 && std::isfinite(io.scale), "invalid IO");
    const int T = g.tokens, H = g.heads, G = g.hn/g.hkv, Dq = g.dq, Dv = g.dv;
    const int P = g.bk*g.history_group, R = T*H;
    require(io.q_head >= size_t(Dq)*sizeof(float) && io.q_token >= size_t(g.hn)*io.q_head &&
            io.out_head >= size_t(Dv)*sizeof(float) && io.out_token >= size_t(g.hn)*io.out_head &&
            io.k_head == size_t(g.kcol)*Dq*sizeof(uint16_t) && io.k_block == size_t(g.hkv)*io.k_head &&
            io.v_head == size_t(Dv)*sizeof(uint16_t) && io.v_token >= size_t(g.hkv)*io.v_head &&
            (!io.mask || io.mask_row >= size_t(io.history)*sizeof(uint16_t)) &&
            io.q_head%4 == 0 && io.q_token%4 == 0 && io.out_head%4 == 0 && io.out_token%4 == 0 &&
            io.v_token%2 == 0 && io.mask_row%2 == 0, "unsupported tensor strides");

    require(nth > 0 && ith >= 0 && ith < nth, "invalid worker index");
    const int head_tiles = 1+(G-1)/H;
    const int jobs_per_tile = g.hkv*head_tiles;
    const int64_t jobs = (1+int64_t(io.queries-1)/T)*jobs_per_tile;
    if (ith >= jobs) return;

    // Per-worker scratch, not retained in the plugin. Q is converted once per
    // query row, state is kept across all history groups of that microtile.
    std::vector<uint16_t> q16(size_t(R)*Dq);
    std::vector<float> u(size_t(R)*Dv), m(R), l(R), mask32;
    std::vector<const void *> qp(R), kb(g.history_group);
    std::vector<float *> up(R), mp(R), lp(R);
    std::vector<const float *> masks(T);
    std::vector<int32_t> prefix(T), visible(T);
    for (int t = 0; t < io.queries;) {
        const int nt = std::min(T, io.queries-t);
        // Round-robin ownership of complete (token tile, KV head, head tile)
        // jobs. Keep every history group of a job on the same worker. Skip
        // mask preparation on workers with no job in this token tile.
        const int64_t first_job = int64_t(t/T)*jobs_per_tile;
        const int64_t first = (ith - first_job%nth + nth)%nth;
        if (first >= jobs_per_tile) {
            t += nt;
            continue;
        }
        int max_visible = 0;
        bool generic = false;
        // Scan actual physical-slot masks once per token tile; never assume
        // that a token position is its physical slot. Fast path: 0/-inf prefix.
        for (int i = 0; i < nt; ++i) {
            int last = io.mask ? 0 : io.history;
            bool seen_invisible = false;
            if (io.mask) {
                const auto * src = reinterpret_cast<const uint16_t *>(bytes(io.mask)+size_t(t+i)*io.mask_row);
                for (int j = 0; j < io.history; ++j) {
                    const uint16_t x = src[j];
                    if (x == 0xfc00u) { seen_invisible = true; continue; }
                    require((x & 0x7c00u) != 0x7c00u, "mask contains NaN or positive infinity");
                    generic |= seen_invisible || (x & 0x7fffu) != 0;
                    last = j+1;
                }
            }
            prefix[i] = last;
            max_visible = std::max(max_visible, last);
        }
        if (generic) {
            // The public ABI accepts either all additive rows or all prefixes.
            mask32.resize(size_t(nt)*io.history);
            for (int i = 0; i < nt; ++i) {
                const auto * src = reinterpret_cast<const uint16_t *>(bytes(io.mask)+size_t(t+i)*io.mask_row);
                widen(src, mask32.data()+size_t(i)*io.history, io.history);
            }
        }
        for (int64_t job = first; job < jobs_per_tile; job += nth) {
            const int kh = int(job/head_tiles);
            const int h = int(job%head_tiles)*H;
            const int nh = std::min(H,G-h);
            std::fill(u.begin(),u.end(),0.0f);
            std::fill(m.begin(),m.end(),-std::numeric_limits<float>::infinity());
            std::fill(l.begin(),l.end(),0.0f);
            for (int i = 0; i < nt; ++i) for (int j = 0; j < nh; ++j) {
                const int a = i*H+j, qh = kh*G+h+j;
                const auto * src = reinterpret_cast<const float *>(bytes(io.q)+size_t(t+i)*io.q_token+size_t(qh)*io.q_head);
                narrow(src,q16.data()+size_t(a)*Dq,Dq);
                qp[a] = q16.data()+size_t(a)*Dq;
                up[a] = u.data()+size_t(a)*Dv;
                mp[a] = m.data()+a;
                lp[a] = l.data()+a;
            }
            for (int ic = 0; ic < max_visible;) {
                const int len = std::min(P,max_visible-ic);
                for (int off = 0; off < len; off += g.bk) {
                    const int slot = ic+off;
                    kb[off/g.bk] = bytes(io.columns)+size_t(slot/g.kcol)*io.k_block+
                                    size_t(kh)*io.k_head+size_t(slot%g.kcol)*sizeof(uint16_t);
                }
                bool full = true;
                for (int i = 0; i < nt; ++i) {
                    visible[i] = std::max(0,std::min(len,prefix[i]-ic));
                    full &= visible[i] == len;
                    if (generic) masks[i] = mask32.data()+size_t(i)*io.history+ic;
                }
                fusion_attention_args a{};
                a.struct_size = sizeof(a);
                a.nt = nt; a.nh = nh; a.len = len;
                a.kb = kb.data(); a.kstride = g.kcol;
                a.vc = bytes(io.v)+size_t(ic)*io.v_token+size_t(kh)*io.v_head;
                a.vstride = io.v_token/sizeof(uint16_t);
                a.mask = generic ? masks.data() : nullptr;
                a.visible = !generic && !full ? visible.data() : nullptr;
                a.scale = io.scale; a.q = qp.data(); a.u = up.data(); a.m = mp.data(); a.l = lp.data();
                const int rc = update(mode,&a);
                if (rc != 0) throw std::runtime_error("Attention plugin: update failed (status " + std::to_string(rc) + ")");
                ic += len;
            }
            for (int i = 0; i < nt; ++i) for (int j = 0; j < nh; ++j) {
                const int a = i*H+j, qh = kh*G+h+j;
                auto * dst = reinterpret_cast<float *>(static_cast<uint8_t *>(io.out)+size_t(t+i)*io.out_token+size_t(qh)*io.out_head);
                require(std::isfinite(l[a]) && l[a] >= 0.0f,"nonfinite/negative online sum");
                const float inv = l[a] > 0.0f ? 1.0f/l[a] : 0.0f;
                for (int d = 0; d < Dv; ++d) dst[d] = l[a] > 0.0f ? u[size_t(a)*Dv+d]*inv : 0.0f;
            }
        }
        t += nt;
    }
}
