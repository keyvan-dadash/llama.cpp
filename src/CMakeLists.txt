llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-rvv1024-scaffold.cpp
    llama-fusion.cpp
    llama-fusion-graph.cpp
    llama-attention-plugin.cpp
    llama-attention-plugin-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

# The RVV1024 ABI header is declaration-only and safe to include on all CPUs.
# The optional implementation remains exclusively in ggml-cpu.
target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-cpu/spacemit)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

target_link_libraries(llama PUBLIC ggml)

option(LLAMA_FUSION "llama: load generated Fusion packages (Linux)" OFF)
if (LLAMA_FUSION)
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "LLAMA_FUSION currently requires Linux")
    endif()
    target_compile_definitions(llama PRIVATE LLAMA_FUSION_DLOPEN)
    target_link_libraries(llama PRIVATE vendor::nlohmann vendor::hash ${CMAKE_DL_LIBS})
    # GGML's private ARCH_FLAGS do not propagate to llama. Compile only the
    # reducer with RVV, leaving the rest of the graph adapter unchanged.
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64" AND GGML_RVV AND NOT GGML_XTHEADVECTOR)
        target_sources(llama PRIVATE llama-fusion-reduce-rvv.cpp)
        target_compile_definitions(llama PRIVATE LLAMA_FUSION_RVV_REDUCE)
        set_source_files_properties(llama-fusion-reduce-rvv.cpp PROPERTIES
            COMPILE_OPTIONS "-march=rv64gcv;-mabi=lp64d"
            SKIP_UNITY_BUILD_INCLUSION ON)
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
