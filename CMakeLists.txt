cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_ARCHITECTURES 90 CACHE STRING "CUDA architectures for Hopper inference")
project(tiny-llama VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Build options ─────────────────────────────────────────────────────────────
option(TINYLLAMA_BUILD_TESTS "Build unit tests" ON)

# ── Compiler flags ────────────────────────────────────────────────────────────
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3> $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O0> $<$<COMPILE_LANGUAGE:CXX>:-g>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O0> $<$<COMPILE_LANGUAGE:CUDA>:-g> $<$<COMPILE_LANGUAGE:CUDA>:-G>)
endif()

# ── cuBLAS ────────────────────────────────────────────────────────────────────
find_package(CUDAToolkit 12.3 REQUIRED)

# ── third-party: safetensors-cpp (header-only, implementation compiled here) ──
set(SAFETENSORS_DIR ${CMAKE_SOURCE_DIR}/third_party/safetensors-cpp)

# ── Source files ──────────────────────────────────────────────────────────────
set(TENSOR_SRCS src/tensor.cu)
set(OPS_SRCS
    src/ops_basic.cu
    src/ops_rope.cu
    src/ops_attention.cu
    src/ops_activation.cu
)
set(LOADER_SRCS src/loader.cc)
set(MODEL_SRCS src/qwen3_model.cc)
set(TOKENIZER_SRCS src/tokenizer.cc)

# ── Core library ──────────────────────────────────────────────────────────────
add_library(tinyllama STATIC
    ${TENSOR_SRCS}
    ${OPS_SRCS}
    ${LOADER_SRCS}
    ${MODEL_SRCS}
    ${TOKENIZER_SRCS}
)
target_include_directories(tinyllama PUBLIC include)
target_include_directories(tinyllama PRIVATE ${SAFETENSORS_DIR})
target_include_directories(tinyllama PRIVATE ${CMAKE_SOURCE_DIR}/third_party/nlohmann)
target_link_libraries(tinyllama PUBLIC CUDA::cublas CUDA::cudart)

set(FLASH_ATTN_DIR "${CMAKE_SOURCE_DIR}/../flash-attention" CACHE PATH
    "FlashAttention source checkout containing hopper/ and csrc/cutlass/")
if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.3)
    message(FATAL_ERROR "FlashAttention-3 requires NVCC >= 12.3")
endif()
if(NOT EXISTS "${FLASH_ATTN_DIR}/hopper/flash_fwd_launch_template.h")
    message(FATAL_ERROR "Set FLASH_ATTN_DIR to the FlashAttention source checkout")
endif()
if(NOT EXISTS "${FLASH_ATTN_DIR}/csrc/cutlass/include/cute/tensor.hpp")
    message(FATAL_ERROR "Missing CUTLASS headers in ${FLASH_ATTN_DIR}/csrc/cutlass/include")
endif()

# Compile Hopper-specific FA3 instructions separately with sm_90a.
add_library(tinyllama_fa3 OBJECT src/ops_flash_attention.cu)
set_target_properties(tinyllama_fa3 PROPERTIES
    CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
target_include_directories(tinyllama_fa3 PRIVATE include
    "${FLASH_ATTN_DIR}/hopper" "${FLASH_ATTN_DIR}/csrc/cutlass/include")
target_compile_options(tinyllama_fa3 PRIVATE
    -gencode=arch=compute_90a,code=sm_90a --expt-relaxed-constexpr)
target_compile_definitions(tinyllama_fa3 PRIVATE
    CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED CUTLASS_ENABLE_GDC_FOR_SM90
    FLASHATTENTION_DISABLE_VARLEN FLASHATTENTION_DISABLE_APPENDKV
    FLASHATTENTION_DISABLE_LOCAL FLASHATTENTION_DISABLE_CLUSTER)
target_link_libraries(tinyllama PRIVATE tinyllama_fa3 CUDA::cuda_driver)

# ── Tests ─────────────────────────────────────────────────────────────────────
if(TINYLLAMA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ── Examples ──────────────────────────────────────────────────────────────────
if(EXISTS ${CMAKE_SOURCE_DIR}/examples/CMakeLists.txt)
    add_subdirectory(examples)
endif()

# ── Server ────────────────────────────────────────────────────────────────────
add_executable(server src/server.cc)
target_link_libraries(server PRIVATE tinyllama)
target_include_directories(server PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party/cpp-httplib
    ${CMAKE_SOURCE_DIR}/third_party/nlohmann
)
if(UNIX)
    target_link_libraries(server PRIVATE pthread)
endif()
