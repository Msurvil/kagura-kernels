cmake_minimum_required(VERSION 3.20)
project(prefill-attn-lse-merge-avx2 VERSION 1.0.0 LANGUAGES CXX)

option(PREFILL_ENABLE_AVX2 "Build the runtime-dispatched x86 AVX2/FMA kernels" ON)
option(PREFILL_SANITIZE "Instrument with ASan and UBSan on GCC or Clang" OFF)
option(PREFILL_BUILD_BENCHMARK "Build lse_merge_bench" ON)

add_library(prefill_lse STATIC
    src/attention.cpp
    src/dispatch.cpp
    src/lse_merge.cpp
    src/scalar.cpp)
add_library(prefill::lse ALIAS prefill_lse)
target_include_directories(prefill_lse PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(prefill_lse PUBLIC cxx_std_20)
set_target_properties(prefill_lse PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(prefill_lse PRIVATE /W4 /permissive- /fp:precise)
else()
    target_compile_options(prefill_lse PRIVATE -Wall -Wextra -Wpedantic)
    # Keep the benchmark baseline and the full reference scalar.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(src/scalar.cpp src/attention.cpp PROPERTIES
            COMPILE_OPTIONS "-fno-vectorize;-fno-slp-vectorize")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set_source_files_properties(src/scalar.cpp src/attention.cpp PROPERTIES
            COMPILE_OPTIONS "-fno-tree-vectorize")
    endif()
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" prefill_arch)
if(MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
    string(TOLOWER "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" prefill_arch)
endif()
if(PREFILL_ENABLE_AVX2 AND prefill_arch MATCHES "^(x86_64|amd64|x64|i.86|x86)$")
    target_sources(prefill_lse PRIVATE src/avx2.cpp)
    target_compile_definitions(prefill_lse PRIVATE PREFILL_HAVE_AVX2=1)
    if(MSVC)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
endif()

if(PREFILL_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "PREFILL_SANITIZE requires GCC or Clang with ASan and UBSan")
    endif()
    target_compile_options(prefill_lse PUBLIC -fsanitize=address,undefined
        -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(prefill_lse PUBLIC -fsanitize=address,undefined)
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(name IN ITEMS merge attention partitions edge_cases bf16 streaming boundaries allocations)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE prefill::lse)
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
endif()

if(PREFILL_BUILD_BENCHMARK)
    add_executable(lse_merge_bench bench/lse_merge_bench.cpp)
    target_link_libraries(lse_merge_bench PRIVATE prefill::lse)
endif()
