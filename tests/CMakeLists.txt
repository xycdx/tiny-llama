# 默认模型路径，ctest 会作为命令行参数传给需要加载模型的测试；
# 可通过 cmake -DTINYLLAMA_TEST_MODEL_DIR=/path/to/model .. 覆盖。
# 手动运行：./tests/test_qwen3_forward <model_path> [config_path]
set(TINYLLAMA_TEST_MODEL_DIR "${CMAKE_SOURCE_DIR}/models/Qwen3-8B"
    CACHE PATH "Default model path passed to tests")

add_executable(test_bf16_loader test_bf16_loader.cc)
target_link_libraries(test_bf16_loader PRIVATE tinyllama)
add_test(NAME bf16_loader COMMAND test_bf16_loader)

add_executable(test_bf16_ops test_bf16_ops.cc)
target_include_directories(test_bf16_ops PRIVATE ${SAFETENSORS_DIR})
target_link_libraries(test_bf16_ops PRIVATE tinyllama)
add_test(NAME bf16_ops COMMAND test_bf16_ops)
set_tests_properties(bf16_ops PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test_flash_attention test_flash_attention.cc)
target_include_directories(test_flash_attention PRIVATE ${SAFETENSORS_DIR})
target_link_libraries(test_flash_attention PRIVATE tinyllama)
add_test(NAME flash_attention COMMAND test_flash_attention)
set_tests_properties(flash_attention PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test_load_model test_load_model.cc)
target_link_libraries(test_load_model PRIVATE tinyllama)
target_include_directories(test_load_model PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party/safetensors-cpp)
add_test(NAME load_model_test COMMAND test_load_model ${TINYLLAMA_TEST_MODEL_DIR})

add_executable(test_qwen3_model test_qwen3_model.cc)
target_link_libraries(test_qwen3_model PRIVATE tinyllama)
add_test(NAME qwen3_model_test COMMAND test_qwen3_model ${TINYLLAMA_TEST_MODEL_DIR})

add_executable(test_qwen3_cuda test_qwen3_cuda.cc)
target_link_libraries(test_qwen3_cuda PRIVATE tinyllama)
add_test(NAME qwen3_cuda_test COMMAND test_qwen3_cuda ${TINYLLAMA_TEST_MODEL_DIR})

add_executable(test_qwen3_forward test_qwen3_forward.cc)
target_link_libraries(test_qwen3_forward PRIVATE tinyllama)
add_test(NAME qwen3_forward_test COMMAND test_qwen3_forward ${TINYLLAMA_TEST_MODEL_DIR})

add_executable(test_qwen3_simple test_qwen3_simple.cc)
target_link_libraries(test_qwen3_simple PRIVATE tinyllama)
add_test(NAME qwen3_simple_test COMMAND test_qwen3_simple ${TINYLLAMA_TEST_MODEL_DIR})

add_executable(test_qwen3_stream test_qwen3_stream.cc)
target_link_libraries(test_qwen3_stream PRIVATE tinyllama)
add_test(NAME qwen3_stream_test COMMAND test_qwen3_stream ${TINYLLAMA_TEST_MODEL_DIR} "Hello" 8)

# Optional in-process bridge for tests/profile_qwen3_torch.py.
set_target_properties(tinyllama PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(profile_qwen3_native SHARED EXCLUDE_FROM_ALL profile_qwen3_native.cc)
target_link_libraries(profile_qwen3_native PRIVATE tinyllama)
