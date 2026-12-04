# Stage 6B.1: KV-cache layout (no generated attention dispatch yet)

Apply both Stage 6B.1 patches. The loader now requires kernel ABI 2.
The on-disk weight format and layout.json are unchanged. Rebuild the library
from the same plan; reuse the existing packed weights only if the generated
layout.json is byte-identical to the package's original file. Stop any running
model before replacing package files.

## Cache contract

- Normal FP16 K and V are retained. The plan selects one additional K tensor
  per covered layer, with GGML dimensions `[KCOL, Dq, ceil(capacity/KCOL), Hkv]`.
  The physical memory order is `[head][block][dimension][lane]`.
- `cpy_k()` keeps the normal `set_rows` dependency and packs only the newly
  written slots into the additional K tensor. It copies exact FP16 bits.
- The ordinary non-transposed FP16 V tensor is consumed as
  `[slot][head][dimension]` (no additional V tensor). This requires `-fa on`.
- Loading a package selects the generated K layout regardless of the legacy
  graph flag. The handwritten graph is bypassed in this mode. With no package,
  the old graph flag, legacy K layout and writer retain their old behavior.
- This is a fresh-cache, single-sequence, CPU FP16 K/V experiment. K-shift and
  KV-state restoration are explicitly unsupported, not silently incorrect.
  Shared/reused KV layers and transposed V are also out of scope.

## Check the packing operation

```sh
c++ -std=c++17 -O2 tests/test-fusion-kv.cpp -o /tmp/test-fusion-kv
/tmp/test-fusion-kv
```

Or build the `test-fusion-kv` CMake target. The test verifies exact FP16 bits,
multiple geometries, sparse/overwritten slots, block boundaries and padding.

## K3 smoke test

With the previous K3 build settings (including `LLAMA_FUSION=ON`), rebuild
`llama-cli`. Set MODEL and PACKAGE to the original GGUF and upgraded package.
Use a fresh cache, keep the test prompt short and disable prompt-cache restores.

```sh
(
    printf '%s\n' "$BASHPID" > /proc/set_ai_thread || exit 1
    LLAMA_RVV1024_GRAPH=0 LLAMA_FUSION_DIR="$PACKAGE" \
        exec taskset -c 8-11 ./build/bin/llama-cli \
            -m "$MODEL" -t 4 -c 2048 -fa on -lv 4 --cache-ram 0
)
```

Look for `Fusion package loaded` and `Fusion K columns layer ...` in the log.
For the Qwen 1.5B model at capacity 2048, the normal K+V consumes 56 MiB and
columns consume another 28 MiB (84 MiB total if the capacity is divisible
by KCOL). The layer's KCOL comes from the actual plan, not a hardcoded 64/128.
Enter one short prompt; prefill and decode still execute through GGML but
populate the new K columns. This is not a performance result. Four cores
suffice for the cache smoke test; the eight-worker generated graph requires
verified two-CG placement in Stage 6B.2.
