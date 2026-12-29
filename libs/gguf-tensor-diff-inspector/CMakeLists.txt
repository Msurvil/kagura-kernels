cmake_minimum_required(VERSION 3.20)
project(gguf_tensor_diff_inspector LANGUAGES CXX)

option(GGDIFF_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(GGDIFF_BENCHMARK "Build the synthetic archive benchmark" ON)

if(GGDIFF_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "Use GCC or Clang for the combined sanitizer build")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(ggdiff
    src/archive.cpp
    src/gguf.cpp
    src/safetensors.cpp
    src/encoding.cpp
    src/compare.cpp
    src/report.cpp)
target_include_directories(ggdiff PUBLIC include)
target_compile_features(ggdiff PUBLIC cxx_std_20)
set_target_properties(ggdiff PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(ggdiff PRIVATE /W4 /permissive- /fp:precise)
    target_compile_definitions(ggdiff PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(ggdiff PRIVATE -Wall -Wextra -Wpedantic -Wconversion -ffp-contract=off)
endif()

add_executable(gguf-tensor-diff-inspector src/main.cpp)
target_link_libraries(gguf-tensor-diff-inspector PRIVATE ggdiff)

include(CTest)
if(BUILD_TESTING)
    foreach(test gguf safetensors topology decode metrics sampling reports allocations boundaries)
        add_executable(test_${test} tests/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE ggdiff)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
    add_executable(test_cli_fixture tests/test_cli.cpp)
    target_link_libraries(test_cli_fixture PRIVATE ggdiff)
    add_test(NAME cli COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:gguf-tensor-diff-inspector>
        -DFIXTURE=$<TARGET_FILE:test_cli_fixture>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.cmake)
endif()

if(GGDIFF_BENCHMARK)
    add_executable(tensor_diff_bench bench/tensor_diff_bench.cpp)
    target_link_libraries(tensor_diff_bench PRIVATE ggdiff)
endif()
