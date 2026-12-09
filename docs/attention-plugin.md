# Standalone generated attention plugin (experimental ABI v1)

This path is independent of the old projection-fusion package and its ABI 2.
The model retains an attention-only library using `dlopen(RTLD_NOW |
RTLD_LOCAL)`, resolves three C symbols once, validates metadata, and closes
it on model destruction. There are no packed weight files, graph-fusion
plans, GGML tensor types, vector types, or C++ objects in the public ABI.

## Host and plugin boundary

The shared contract is `src/llama-attention-abi.h`. Copy it verbatim into
FusionGen's future library generator. A library exports:

- `fusion_attention_abi_version()` (returns 1),
- `fusion_attention_get_info(mode, out)` (caller sets `struct_size`),
- `fusion_attention_update(mode, args)` (one query/head microtile, one KV
  head, one group of history blocks; caller sets `struct_size`).

Modes 0 and 1 mean prefill and decode. The two mode descriptors report
geometry, VLEN, KCOL, T/H/BK/BV/J/PG. Metadata functions must be callable
without RVV instructions, even on a different core from the compute core.
Do not run vector instructions in library constructors. `update` must
check actual runtime VLEN before any arithmetic, propagate the generated
`update_blocks` status, and never retain the passed pointers. Convert each
opaque FP16 pointer to the corresponding `_Float16 *` in the wrapper; do
not reinterpret an array of pointers as a different pointer-array type.
`tests/attention-plugin/generated-wrapper.cpp` illustrates the contract
for the selected headers (test-only; production generation/build is a
separate FusionGen task).

The host uses the original Qwen graph, ordinary projections/RoPE and Wo.
The standard cached-attention graph builder replaces only its MHA node
with a CPU `GGML_OP_CUSTOM` attention node named `fusion_attention`.
The node returns the ordinary `[Dv,Hn,queries,1]` FP32 output, then the
existing reshape/output projection follows. This is a graph-level
replacement, not a change to the low-level `GGML_OP_FLASH_ATTN_EXT` opcode.
The plugin is called through its stored function pointer, not `dlsym` in
the tile loop. Old `GGML_FA_SCHEDULE` values keep their original meaning
when the plugin is absent. The native FA-specific profiler will not
classify the custom opcode as native FA; use the named node in core traces
or add dedicated timing later.

For this first experiment we reuse the existing KCOL128 shadow cache and
its producer-side writer; physical order is `[block][head][dim][lane]`
(the GGML dimension order is reversed). Ordinary K is still updated for
normal cache semantics. Both K and V stores are explicit graph sources of
the custom op. No K packing occurs during attention. Each logical BK must
divide KCOL. V is an ordinary strided FP16 cache (actual stride in elements
comes from the tensor). The host scans actual physical-slot masks, uses
prefix lengths only for true zero/-inf prefixes, and otherwise converts to
FP32 additive masks. It preserves per-row online M/L/U, converts FP32 Q to
FP16, normalizes once, and handles token/head/history tails. The adapter
uses per-call C++ scratch vectors and scalar/GGML conversion routines; it
is not yet optimized or timed separately from the generated kernel.

## Build and configure

On the existing build directory, keep the same architecture/build flags,
and enable the existing Linux dynamic loader option:

```sh
cmake -S . -B build -DLLAMA_FUSION=ON
cmake --build build -j4
```

This compiles the consumer only. A compatible production `libfusion.so`
will be built by FusionGen in the next step. Do not use the historical
ABI 2 `libfusion.so` or the scalar test DSO for performance experiments.

Once a production library exists, configure the process BEFORE model load:

```sh
unset LLAMA_FUSION_DIR
export LLAMA_RVV1024_GRAPH=0 LLAMA_FUSION_PREFILL=0 GGML_RVV1024_DECODE6=0
export GGML_FA_SCHEDULE=original
export LLAMA_ATTENTION_LIB=/absolute/path/to/libfusion.so
```

Start a fresh process for every variant. This is not a hot reload API.
Unset `LLAMA_ATTENTION_LIB` for the native baseline. Explicit opt-in errors
are fatal, not silent fallback to the original attention implementation.
The loader logs actual kernel descriptors at model load; runtime VLEN is
checked by the library update on the compute core. Only load trusted code.

Scope: Qwen2/Qwen2.5 12 Q heads, 2 KV heads, Dq=Dv=128; CPU-only (`-ngl 0`),
one sequence/stream, FA enabled, FP16 K/V, non-transposed V, one actual
compute thread. The callback rejects multiple compute threads, not graph
reservation (llama-bench sets its thread count later). No gathered KV row
lists, bias/softcap/sinks, context shifts, or state restoration. Keep the
initial tests fresh. llama-bench caches depth states; with positive depth
use separate invocations (`-r 1`) to avoid attempted state restoration,
or use a fresh-context custom benchmark. No affinity setting or K3 procfs
access is performed by this adapter. Use the existing external pinning
and A100 access setup. Baseline and plugin must use the same model/build,
thread count, context and KV types. End-to-end timing includes the shadow
K update and host adapter; the mathematical profile did not model those.

## Host validation

From the llama.cpp checkout with this patch applied, using the current
FusionGen generated pair:

```sh
sh tests/attention-plugin/run.sh /absolute/path/to/generated/attention
```

The test uses the real generated scalar reference headers behind an actual
shared-library boundary. It checks full attention output versus a dense
FP16-Q reference, causal and arbitrary additive masks, all-masked rows,
multiple history groups, physically blocked K columns, padded Q/V/output
strides and wrong/missing ABI library rejection. Requires a compiler with
`_Float16`, Python 3 and Linux dlopen. The script accepts `CXX` and
`CXXFLAGS`; on RV64 a suitable `-march`/`-mabi` may be required. Pin and
prepare the target core externally if running the test there. This does not test the actual GGML
graph on K3, native RVV execution, or performance.
