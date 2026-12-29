# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(avx-q2k-moe VERSION 1.0.0 LANGUAGES CXX)

include(CheckCXXSourceCompiles)
include(CTest)
option(Q2K_ENABLE_SIMD "Build supported x86 SIMD kernels" ON)
option(Q2K_SANITIZE "Enable ASan and UBSan with GCC or Clang" OFF)
option(Q2K_BUILD_BENCHMARK "Build bench_q2k" ${PROJECT_IS_TOP_LEVEL})

function(q2k_options target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                               -Wshadow -ffp-contract=off)
    endif()
    if(Q2K_SANITIZE)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "Q2K_SANITIZE requires GCC or Clang with the GNU driver")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                               -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

add_library(avx_q2k_moe STATIC src/format.cpp src/expert.cpp src/dispatch.cpp src/scalar.cpp)
add_library(q2k::moe ALIAS avx_q2k_moe)
target_compile_features(avx_q2k_moe PUBLIC cxx_std_20)
target_include_directories(avx_q2k_moe PUBLIC include)
q2k_options(avx_q2k_moe)

# Probe the intrinsics as well as the flags. Keep ISA flags local to each
# kernel, including on CPUs where neither kernel can run.
function(q2k_simd)
    if(MSVC)
        set(avx2 /arch:AVX2)
        set(vnni /arch:AVX2)
    else()
        set(avx2 -mavx2)
        set(vnni -mavx2 -mavxvnni)
    endif()
    set(CMAKE_REQUIRED_FLAGS "${avx2}")
    check_cxx_source_compiles("#include <immintrin.h>
        int main() {
            __m256i x = _mm256_set1_epi32(1);
            return _mm256_extract_epi32(_mm256_maddubs_epi16(x, x), 0);
        }" Q2K_COMPILER_AVX2)
    if(Q2K_COMPILER_AVX2)
        target_sources(avx_q2k_moe PRIVATE src/avx2.cpp)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2}")
        target_compile_definitions(avx_q2k_moe PRIVATE Q2K_HAS_AVX2)
        string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni})
        check_cxx_source_compiles("#include <immintrin.h>
            int main() {
                __m256i x = _mm256_set1_epi32(1);
                return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(x, x, x), 0);
            }" Q2K_COMPILER_AVXVNNI)
        if(Q2K_COMPILER_AVXVNNI)
            target_sources(avx_q2k_moe PRIVATE src/avx_vnni.cpp)
            set_source_files_properties(src/avx_vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni}")
            target_compile_definitions(avx_q2k_moe PRIVATE Q2K_HAS_AVXVNNI)
        endif()
    endif()
endfunction()
if(Q2K_ENABLE_SIMD)
    q2k_simd()
endif()

if(BUILD_TESTING AND PROJECT_IS_TOP_LEVEL)
    add_executable(q2k_tests tests/test_q2k.cpp)
    target_link_libraries(q2k_tests PRIVATE q2k::moe)
    q2k_options(q2k_tests)
    foreach(group format validation oracle forward)
        add_test(NAME q2k_${group} COMMAND q2k_tests ${group})
    endforeach()
    foreach(backend scalar avx2 avx-vnni)
        add_test(NAME q2k_parity_${backend} COMMAND q2k_tests ${backend})
        set_tests_properties(q2k_parity_${backend} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

if(Q2K_BUILD_BENCHMARK)
    add_executable(bench_q2k bench/bench_q2k.cpp)
    target_link_libraries(bench_q2k PRIVATE q2k::moe)
    q2k_options(bench_q2k)
endif()
