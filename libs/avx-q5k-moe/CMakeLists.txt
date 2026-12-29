# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(avx_q5k_moe VERSION 1.0.0 LANGUAGES CXX)

include(CTest)
include(CheckCXXSourceCompiles)
option(Q5K_SIMD "Build supported x86 SIMD kernels" ON)
option(Q5K_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(Q5K_BUILD_BENCH "Build the single-threaded expert benchmark" ON)

function(q5k_options target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    endif()
    if(Q5K_SANITIZE)
        if(MSVC)
            message(FATAL_ERROR "The combined ASan + UBSan build requires GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                               -fno-sanitize-recover=all -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

add_library(q5k STATIC src/quantize.cpp src/expert.cpp src/scalar.cpp src/dispatch.cpp)
add_library(q5k::q5k ALIAS q5k)
target_include_directories(q5k PUBLIC include)
q5k_options(q5k)

if(Q5K_SIMD)
    if(MSVC)
        set(avx2_flag "/arch:AVX2")
        set(vnni_flag "/arch:AVX2")
    else()
        set(avx2_flag "-mavx2")
        set(vnni_flag "-mavxvnni")
    endif()
    set(saved_flags "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "${saved_flags} ${avx2_flag}")
    check_cxx_source_compiles([=[
        #include <immintrin.h>
        int main() {
            __m256i v = _mm256_set1_epi8(1);
            return _mm256_extract_epi32(_mm256_maddubs_epi16(v, v), 0);
        }
    ]=] Q5K_CAN_AVX2)
    if(Q5K_CAN_AVX2)
        target_sources(q5k PRIVATE src/avx2.cpp)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flag}")
        target_compile_definitions(q5k PRIVATE Q5K_HAVE_AVX2)
        set(CMAKE_REQUIRED_FLAGS "${saved_flags} ${vnni_flag}")
        check_cxx_source_compiles([=[
            #include <immintrin.h>
            int main() {
                __m256i v = _mm256_set1_epi8(1);
                return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(v, v, v), 0);
            }
        ]=] Q5K_CAN_AVXVNNI)
        if(Q5K_CAN_AVXVNNI)
            target_sources(q5k PRIVATE src/avx_vnni.cpp)
            set_source_files_properties(src/avx_vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flag}")
            target_compile_definitions(q5k PRIVATE Q5K_HAVE_AVXVNNI)
        endif()
    endif()
    set(CMAKE_REQUIRED_FLAGS "${saved_flags}")
endif()

if(BUILD_TESTING)
    add_executable(test_q5k tests/test.cpp)
    target_link_libraries(test_q5k PRIVATE q5k)
    q5k_options(test_q5k)
    foreach(group IN ITEMS format accuracy views scalar avx2 avx-vnni auto)
        add_test(NAME q5k.${group} COMMAND test_q5k ${group})
        set_tests_properties(q5k.${group} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

if(Q5K_BUILD_BENCH)
    add_executable(bench_q5k bench/bench.cpp)
    target_link_libraries(bench_q5k PRIVATE q5k)
    q5k_options(bench_q5k)
endif()
