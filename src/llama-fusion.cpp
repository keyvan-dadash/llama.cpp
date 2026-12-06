#include "llama-fusion.h"
#include "llama-mmap.h"

#include <stdexcept>

#ifdef LLAMA_FUSION_DLOPEN
#include "llama-model.h"
#include "llama-model-loader.h"

#include "hash/hash.h"
#include <nlohmann/json.hpp>
#include <dlfcn.h>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace {
using json = nlohmann::json;

void require(bool ok, const std::string & why) {
    if (!ok) {
        throw std::runtime_error("Fusion: " + why);
    }
}

std::string read_text(const std::string & path) {
    llama_file file(path.c_str(), "rb");
    std::string text(file.size(), '\0');
    file.read_raw(text.data(), text.size());
    return text;
}

template<class T> T symbol(void * lib, const char * name) {
    dlerror();
    void * p = dlsym(lib, name);
    const char * err = dlerror();
    if (err || !p) {
        throw std::runtime_error(std::string("Fusion: missing symbol ") + name + (err ? ": " + std::string(err) : ""));
    }
    return reinterpret_cast<T>(p);
}

// Check the source GGUF bytes, NOT a potentially CPU-repacked backend tensor.
// A single raw tensor can be used by multiple lane-width blobs.
std::string source_hash(const llama_model_loader & ml, const llama_mmap & original,
        const std::string & name, int64_t in, int64_t out,
        std::unordered_map<std::string, std::string> & hashes) {
    const auto * w = ml.get_weight(name.c_str());
    require(w && w->idx == 0 && w->tensor && w->tensor->type == GGML_TYPE_Q4_0 &&
            w->tensor->ne[0] == in && w->tensor->ne[1] == out &&
            w->tensor->ne[2] == 1 && w->tensor->ne[3] == 1,
            "source Q4_0 tensor shape/type mismatch: " + name);
    const size_t bytes = ggml_nbytes(w->tensor);
    require(w->offs <= original.size() && bytes <= original.size() - w->offs,
            "source tensor outside GGUF: " + name);
    auto it = hashes.find(name);
    if (it == hashes.end()) {
        const auto * base = static_cast<const uint8_t *>(original.addr());
        it = hashes.emplace(name, hash_sha256_hex(base + w->offs, bytes)).first;
    }
    return it->second;
}

// Model identity and geometry are cheap checks; the raw Q/Wo hashes below
// also distinguish different fine-tunes with identical architecture/shape.
void check_identity(const json & value, const std::string & expected, const char * field) {
    require(value.is_null() || value.get<std::string>() == expected,
            std::string(field) + " does not match model");
}
} // namespace
#endif

llama_fusion::llama_fusion() = default;
llama_fusion::~llama_fusion() {
#ifdef LLAMA_FUSION_DLOPEN
    if (library) {
        dlclose(library);
    }
#endif
}

std::unique_ptr<llama_fusion> llama_fusion::load(const std::string & dir,
        const llama_model & model, const llama_model_loader & ml) {
#ifndef LLAMA_FUSION_DLOPEN
    (void) dir;
    (void) model;
    (void) ml;
    throw std::runtime_error("Fusion: rebuild llama.cpp with -DLLAMA_FUSION=ON on Linux");
#else
    require(ml.files.size() == 1, "requires a single file-backed GGUF");
    const auto raw = read_text(dir + "/layout.json");
    const auto layout = json::parse(raw);
    const auto index = json::parse(read_text(dir + "/weights.json"));
    require(layout.at("layout_version") == 2 && index.at("version") == 2 &&
            index.at("format") == "fusion-q4-weights" && index.at("alignment") == 64 &&
            index.at("weights_file") == "weights.bin", "unsupported weight layout");
    const auto id = hash_sha256_hex(raw.data(), raw.size());
    require(index.at("layout_sha256") == id, "layout and weight index disagree");
    check_identity(layout.at("model"), model.name, "layout model name");
    check_identity(layout.at("architecture"), ml.get_arch_name(), "layout architecture");
    check_identity(index.at("source").at("model"), model.name, "weight model name");
    check_identity(index.at("source").at("architecture"), ml.get_arch_name(), "weight architecture");

    // Acquire both resources under RAII before publishing anything on the model.
    std::unique_ptr<llama_fusion> f(new llama_fusion);
    f->library = dlopen((dir + "/libfusion.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!f->library) {
        throw std::runtime_error(std::string("Fusion: dlopen: ") + dlerror());
    }
    const auto abi = symbol<int (*)()>(f->library, "fusion_abi_version");
    require(abi() == 2, "kernel ABI version mismatch (regenerate libfusion.so for ABI 2)");
    const auto library_id = symbol<const char * (*)()>(f->library, "fusion_layout_id")();
    require(library_id && id == library_id, "library and layout disagree");
    f->vlen_bits = symbol<int (*)()>(f->library, "fusion_vlen_bits")();
    f->group_count = symbol<int (*)()>(f->library, "fusion_group_count")();
    f->worker_count = symbol<int (*)()>(f->library, "fusion_worker_count")();
    f->prefill = symbol<prefill_fn>(f->library, "fusion_prefill");
    f->phase = symbol<phase_fn>(f->library, "fusion_phase");
    const auto macro_tokens = symbol<int (*)(int)>(f->library, "fusion_macro_tokens");
    const auto scratch_bytes = symbol<size_t (*)(int, int)>(f->library, "fusion_scratch_bytes");
    f->computing_groups = layout.at("computing_groups").get<int>();
    f->cores_per_cg = layout.at("cores_per_cg").get<int>();
    const auto & groups = layout.at("layer_groups");
    require(f->vlen_bits > 0 && layout.at("vlen_bits") == f->vlen_bits &&
            f->group_count > 0 && groups.size() == size_t(f->group_count) &&
            f->computing_groups > 0 && f->cores_per_cg > 0 && f->worker_count > 0 &&
            int64_t(f->computing_groups)*f->cores_per_cg == f->worker_count,
            "library topology disagrees with layout");

    llama_file packed((dir + "/weights.bin").c_str(), "rb");
    f->mapped_bytes = packed.size();
    require(f->mapped_bytes && index.at("bytes") == f->mapped_bytes, "packed file size mismatch");
    f->mapping = std::make_unique<llama_mmap>(&packed, 0);
    const auto * base = static_cast<const uint8_t *>(f->mapping->addr());
    require(index.at("weights_sha256") == hash_sha256_hex(base, f->mapped_bytes), "packed file hash mismatch");
    // Temporary, read-only mapping for raw source verification. No tensor copies.
    llama_mmap original(ml.files.front().get(), 0);
    const auto & hp = model.hparams;
    f->layers.resize(hp.n_layer());
    const auto & layer_index = index.at("layers");
    size_t next = 0, loaded = 0;
    std::unordered_map<std::string, std::string> hashes;
    for (int gi = 0; gi < f->group_count; ++gi) {
        const auto & g = groups.at(gi);
        const auto & geo = g.at("geometry");
        const auto & specs = g.at("layouts");
        const auto & workers = g.at("workers");
        const int T = macro_tokens(gi);
        const int kcol = g.at("KCOL").get<int>();
        require(g.at("layer_group") == gi && T > 0 && g.at("T") == T && kcol > 0 &&
                workers.size() == size_t(f->worker_count), "invalid layer group or macro-tile");
        const int64_t n = geo.at("N").get<int>(), hn = geo.at("Hn").get<int>(), hkv = geo.at("Hkv").get<int>();
        const int64_t dq = geo.at("Dq").get<int>(), dv = geo.at("Dv").get<int>();
        for (const auto & layer_id : g.at("layers")) {
            const int il = layer_id.get<int>();
            require(il >= 0 && size_t(il) < f->layers.size() && f->layers[il].group == -1,
                    "invalid/duplicate model layer");
            require(n == hp.n_embd && hn == hp.n_head(il) && hkv == hp.n_head_kv(il) &&
                    dq == hp.n_embd_head_k(il) && dv == hp.n_embd_head_v(il),
                    "model layer geometry mismatch: " + std::to_string(il));
            auto & l = f->layers[il];
            l.group = gi;
            l.macro_tokens = T;
            l.kcol = kcol;
            l.rope_dims = geo.at("rope_dims").get<int>();
            l.q_norm = geo.value("q_norm", false);
            const auto & entry = layer_index.at(std::to_string(il));
            const auto & blobs = entry.at("layouts");
            require(entry.at("layer_group") == gi && blobs.size() == specs.size(), "weight layer index mismatch");
            // Repacker emits layer groups/layers in plan order and names in
            // sorted order. Check that the ranges are aligned, non-overlapping
            // and refer to the correct tensor (not merely the same byte count).
            std::unordered_map<std::string, const void *> pointers;
            for (auto it = specs.begin(); it != specs.end(); ++it) {
                const auto & name = it.key();
                const auto & spec = it.value();
                const auto & blob = blobs.at(name);
                const size_t bytes = spec.at("bytes").get<size_t>();
                const size_t off = blob.at("offset").get<size_t>();
                require(next <= std::numeric_limits<size_t>::max() - 63 &&
                        off == ((next + 63) & ~size_t(63)) && bytes && blob.at("bytes") == bytes &&
                        off <= f->mapped_bytes && bytes <= f->mapped_bytes - off,
                        "invalid packed range: " + name);
                const bool q = spec.at("kind") == "q";
                require(q || spec.at("kind") == "wo", "unknown projection layout");
                const auto tensor = "blk." + std::to_string(il) + (q ? ".attn_q.weight" : ".attn_output.weight");
                require(blob.at("tensor") == tensor && blob.at("source_sha256") ==
                        source_hash(ml, original, tensor, q ? n : hn*dv, q ? hn*dq : n, hashes),
                        "original tensor hash mismatch: " + tensor);
                pointers.emplace(name, base + off);
                next = off + bytes;
            }
            // The library/layout ID check above binds these rectangles to the
            // actual generated schedule. A worker contributes to a token iff
            // at least one of its token/head rectangles contains that token.
            // Old ABI2 packages without units retain the all-worker reduction.
            if (f->worker_count <= 8) {
                l.reduce_masks.assign(T, 0);
            }
            for (int wi = 0; wi < f->worker_count; ++wi) {
                const auto & w = workers.at(wi);
                worker row;
                row.scratch_bytes = scratch_bytes(gi, wi);
                const bool idle = w.value("idle", false);
                require(w.at("worker") == wi && idle == (row.scratch_bytes == 0), "worker/scratch mismatch");
                if (!idle) {
                    const auto q = w.at("q_layout").get<std::string>();
                    const auto wo = w.at("wo_layout").get<std::string>();
                    require(specs.at(q).at("kind") == "q" && specs.at(wo).at("kind") == "wo", "worker projection mismatch");
                    row.wq = pointers.at(q);
                    row.wo = pointers.at(wo);
                    if (!l.reduce_masks.empty()) {
                        if (!w.contains("units")) {
                            l.reduce_masks.clear();
                        } else {
                            const auto & units = w.at("units");
                            require(units.is_array() && !units.empty(), "active worker has no work rectangles");
                            for (const auto & tile : units) {
                                const int64_t first = tile.at("token_start").get<int64_t>();
                                const int64_t count = tile.at("token_count").get<int64_t>();
                                require(first >= 0 && first < T && count > 0 && count <= T - first,
                                        "invalid reduction token range");
                                for (int64_t t = first; t < first + count; ++t) {
                                    l.reduce_masks[t] |= static_cast<unsigned char>(1u << wi);
                                }
                            }
                        }
                    }
                }
                l.workers.push_back(row);
            }
            for (const auto mask : l.reduce_masks) {
                require(mask != 0, "macro token has no contributing worker");
            }
            ++loaded;
        }
    }
    require(loaded > 0 && loaded == layer_index.size() && next == f->mapped_bytes, "incomplete packed layer index");
    return f;
#endif
}
