# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(simd-q8-quant VERSION 1.0.0 LANGUAGES CXX)

option(SIMD_Q8_SIMD "Build runtime-dispatched x86 kernels when available" ON)
option(SIMD_Q8_SANITIZERS "Enable ASan and UBSan (GCC/Clang)" OFF)
option(SIMD_Q8_BENCHMARK "Build bench_q8_quant" ON)
include(CTest)
include(CheckCXXSourceCompiles)

function(q8_settings target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    target_include_directories(${target} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                               -ffp-contract=off)
    endif()
    if(SIMD_Q8_SANITIZERS)
        if(MSVC)
            message(FATAL_ERROR "Use GCC or Clang for the combined ASan/UBSan build")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                               -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PUBLIC -fsanitize=address,undefined)
    endif()
endfunction()

add_library(simd-q8-quant STATIC src/dispatch.cpp src/scalar.cpp)
q8_settings(simd-q8-quant)

# Probe the compiler for the target ISA, never the build host's CPU.
# ISA flags apply only to these object files, including on MSVC.
function(q8_add_simd)
    if(MSVC)
        set(flags /arch:AVX2)
    else()
        set(flags -mavx2 -mfma -mf16c)
    endif()
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${flags})
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256 x = _mm256_set1_ps(1.0f);
            __m256i i = _mm256_cvtepi8_epi32(_mm_setzero_si128());
            x = _mm256_fmadd_ps(x, x, _mm256_cvtepi32_ps(i));
            return _mm_cvtsi128_si32(_mm256_cvtps_ph(x, 0));
        }" Q8_COMPILER_AVX2)
    if(NOT Q8_COMPILER_AVX2)
        return()
    endif()
    add_library(q8_avx2 OBJECT src/simd.cpp)
    q8_settings(q8_avx2)
    target_compile_options(q8_avx2 PRIVATE ${flags})
    target_sources(simd-q8-quant PRIVATE $<TARGET_OBJECTS:q8_avx2>)
    target_compile_definitions(simd-q8-quant PRIVATE Q8_HAVE_AVX2)

    if(NOT MSVC)
        list(APPEND flags -mavxvnni)
    endif()
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${flags})
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256i x = _mm256_setzero_si256();
            return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(x, x, x), 0);
        }" Q8_COMPILER_VNNI)
    if(Q8_COMPILER_VNNI)
        add_library(q8_vnni OBJECT src/simd.cpp)
        q8_settings(q8_vnni)
        target_compile_options(q8_vnni PRIVATE ${flags})
        target_compile_definitions(q8_vnni PRIVATE Q8_BUILD_VNNI)
        target_sources(simd-q8-quant PRIVATE $<TARGET_OBJECTS:q8_vnni>)
        target_compile_definitions(simd-q8-quant PRIVATE Q8_HAVE_VNNI)
    endif()
endfunction()

if(SIMD_Q8_SIMD)
    q8_add_simd()
endif()

if(BUILD_TESTING)
    add_executable(test_q8_quant tests/test_quant.cpp)
    target_link_libraries(test_q8_quant PRIVATE simd-q8-quant)
    q8_settings(test_q8_quant)
    foreach(test IN ITEMS layout quantization activation accuracy)
        add_test(NAME ${test} COMMAND test_q8_quant ${test})
    endforeach()
endif()

if(SIMD_Q8_BENCHMARK)
    add_executable(bench_q8_quant bench/bench.cpp)
    target_link_libraries(bench_q8_quant PRIVATE simd-q8-quant)
    q8_settings(bench_q8_quant)
endif()
