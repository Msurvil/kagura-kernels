# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(avx-q4k-moe VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
include(CTest)
option(Q4K_BUILD_BENCH "Build bench_q4k" ON)
option(Q4K_ENABLE_SIMD "Compile x86-64 AVX2 and AVX-VNNI kernels" ON)
option(Q4K_SANITIZE "Run with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(Q4K_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "Q4K_SANITIZE requires GCC or Clang with ASan and UBSan")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(avx-q4k-moe STATIC src/format.cpp src/scalar.cpp src/dispatch.cpp src/expert.cpp)
target_include_directories(avx-q4k-moe PUBLIC include)
target_compile_features(avx-q4k-moe PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(avx-q4k-moe PRIVATE /W4 /fp:precise)
else()
    target_compile_options(avx-q4k-moe PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

if(Q4K_ENABLE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    include(CheckCXXSourceCompiles)
    if(MSVC)
        set(avx2_flags /arch:AVX2)
        set(vnni_flags /arch:AVX2)
    else()
        set(avx2_flags -mavx2)
        set(vnni_flags -mavx2 -mavxvnni)
    endif()
    target_sources(avx-q4k-moe PRIVATE src/avx2.cpp)
    set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flags}")
    target_compile_definitions(avx-q4k-moe PRIVATE Q4K_HAVE_AVX2)

    # Check for VEX-encoded intrinsics separately from AVX-512 VNNI.
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            auto v = _mm256_set1_epi32(1);
            v = _mm256_dpbusd_avx_epi32(v, v, v);
            return _mm256_extract_epi32(_mm256_dpwssd_avx_epi32(v, v, v), 0);
        }" Q4K_COMPILER_HAS_AVX_VNNI)
    cmake_pop_check_state()
    if(Q4K_COMPILER_HAS_AVX_VNNI)
        target_sources(avx-q4k-moe PRIVATE src/avx_vnni.cpp)
        set_source_files_properties(src/avx_vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
        target_compile_definitions(avx-q4k-moe PRIVATE Q4K_HAVE_AVX_VNNI)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(test_q4k tests/test_q4k.cpp)
    target_link_libraries(test_q4k PRIVATE avx-q4k-moe)
    foreach(suite IN ITEMS format activations validation kernels forward)
        add_test(NAME q4k_${suite} COMMAND test_q4k ${suite})
    endforeach()
endif()

if(Q4K_BUILD_BENCH)
    add_executable(bench_q4k bench/bench_q4k.cpp)
    target_link_libraries(bench_q4k PRIVATE avx-q4k-moe)
endif()
