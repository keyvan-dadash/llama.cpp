# Generated Fusion packages: Stage 6A

This opt-in experiment loads a package at model construction and owns it for
that model's lifetime. It does NOT dispatch to the generated kernel yet.
The handwritten RVV1024 path and ordinary GGML graph are unchanged.

Build the existing K3 llama.cpp configuration with `-DLLAMA_FUSION=ON` added
(Linux only). The loader reuses the repository's JSON, hash, and mmap helpers.
No external development packages or link-time dependency on libfusion.so.

The package directory must contain these four files, produced together by
fusion-gen's Stage 6A revision:

```
libfusion.so
layout.json
weights.bin
weights.json
```

Keep the original single-file GGUF and all four package files immutable while
a model is loaded. Only use locally generated/trusted shared libraries:
`dlopen()` executes code; hashes detect accidental mismatch, not malicious code.
The loader checks the ABI, exact layout SHA-256, packed size/hash, model/layer
geometry, raw source Q/Wo hashes, aligned blob ranges and worker metadata.
It maps `weights.bin` read-only once, and retains per-layer/worker blob-base
pointers. No weight copying, new GGUF tensors, or new GGML backend is needed.
Hash verification reads the packed weights and original Q/Wo data at startup;
this is not part of kernel execution. It does not hash the entire original model.

From the llama.cpp root (use your actual build directory):

```sh
export MODEL=/absolute/path/to/original-q4_0.gguf
export PACKAGE=/absolute/path/to/fusion/package
LLAMA_RVV1024_GRAPH=0 LLAMA_FUSION_DIR="$PACKAGE" \
  ./build/bin/llama-cli -m "$MODEL" -ngl 0 -t 8 -p 'Hello' -n 1 \
  --no-conversation --no-warmup
```

Expected log: `Fusion package loaded: 1 groups, 8 workers, VLEN=1024, 78.75 MiB
(loading only; graph unchanged)` for the Qwen 8-CU plan. The prompt still uses
ordinary GGML. The VLEN and worker count in this message describe the plan,
not verified CPU affinity or actual per-hart vector length.

For a negative smoke test set `LLAMA_FUSION_DIR="$PACKAGE/missing"`; model load
must fail, not silently run GGML. For the unmodified baseline leave the variable
unset. The opt-in is evaluated for file-backed, non-vocab-only model loads.

Stage 6B will connect the graph, prepare activations and KV data, and verify
actual A100 worker placement. Nothing in Stage 6A changes KV cache layouts.
