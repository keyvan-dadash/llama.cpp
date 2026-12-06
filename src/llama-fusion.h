#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llama_model_loader;
struct llama_mmap;
struct FusionArgs; // defined by fusion-gen's kernel.h; no RVV headers here

// One read-only package per model. The graph adapter will borrow these
// pointers; neither the library nor its mapping may outlive the model.
struct llama_fusion {
    struct worker {
        const void * wq = nullptr;
        const void * wo = nullptr;
        size_t scratch_bytes = 0;
    };
    struct layer {
        int group = -1; // absent from the plan: use GGML
        int macro_tokens = 0;
        int kcol = 0;
        int rope_dims = 0;
        bool q_norm = false;
        std::vector<worker> workers;
        // One active-worker bitmask per macro token. Empty for old layouts
        // without ownership metadata, or topologies beyond eight workers.
        std::vector<unsigned char> reduce_masks;
    };

    using prefill_fn = int (*)(int, int, const FusionArgs *, void *);
    using phase_fn = int (*)(int, int, int, const FusionArgs *, void *);

    static std::unique_ptr<llama_fusion> load(const std::string & dir,
            const llama_model & model, const llama_model_loader & ml);
    ~llama_fusion();
    llama_fusion(const llama_fusion &) = delete;
    llama_fusion & operator=(const llama_fusion &) = delete;

    int vlen_bits = 0;
    int computing_groups = 0;
    int cores_per_cg = 0;
    int worker_count = 0;
    int group_count = 0;
    size_t mapped_bytes = 0;
    std::vector<layer> layers; // indexed by model layer, not geometry group
    prefill_fn prefill = nullptr;
    phase_fn phase = nullptr;

private:
    llama_fusion();
    void * library = nullptr;
    std::unique_ptr<llama_mmap> mapping;
};
