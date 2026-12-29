# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(avx-q8k-gemv VERSION 1.0.0 LANGUAGES CXX)

include(CTest)
include(CheckCXXSourceCompiles)
option(Q8K_SIMD "Build x86 SIMD kernels when supported by the compiler" ON)
option(Q8K_BUILD_BENCH "Build bench_q8k" ON)
option(Q8K_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

function(q8k_target target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /fp:strict /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                                                -Wshadow -ffp-contract=off)
    endif()
    if(Q8K_SANITIZE)
        if(MSVC)
            message(FATAL_ERROR "The combined ASan and UBSan build requires GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                                                -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PUBLIC -fsanitize=address,undefined)
    endif()
endfunction()

add_library(avx-q8k-gemv STATIC src/dispatch.cpp src/scalar.cpp)
add_library(q8k::q8k ALIAS avx-q8k-gemv)
target_include_directories(avx-q8k-gemv PUBLIC include)
q8k_target(avx-q8k-gemv)

# Probe the actual intrinsics and scope ISA flags to the corresponding files.
set(have_avx2 0)
set(have_vnni 0)
if(Q8K_SIMD)
    if(MSVC)
        set(avx2_flag /arch:AVX2)
        set(vnni_flag /arch:AVX2)
    else()
        set(avx2_flag -mavx2)
        set(vnni_flag -mavxvnni)
    endif()
    set(saved_flags "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "${saved_flags} ${avx2_flag}")
    check_cxx_source_compiles([=[
        #include <immintrin.h>
        int main() {
            __m256i v = _mm256_cvtepi8_epi16(_mm_set1_epi8(2));
            return _mm256_extract_epi32(_mm256_madd_epi16(v, v), 0);
        }
    ]=] Q8K_COMPILER_AVX2)
    if(Q8K_COMPILER_AVX2)
        set(have_avx2 1)
        target_sources(avx-q8k-gemv PRIVATE src/avx2.cpp)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flag}")
        set(CMAKE_REQUIRED_FLAGS "${saved_flags} ${vnni_flag}")
        check_cxx_source_compiles([=[
            #include <immintrin.h>
            int main() {
                __m256i v = _mm256_set1_epi32(1);
                return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(v, v, v), 0);
            }
        ]=] Q8K_COMPILER_VNNI)
        if(Q8K_COMPILER_VNNI)
            set(have_vnni 1)
            target_sources(avx-q8k-gemv PRIVATE src/vnni.cpp)
            set_source_files_properties(src/vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flag}")
        endif()
    endif()
    set(CMAKE_REQUIRED_FLAGS "${saved_flags}")
endif()
target_compile_definitions(avx-q8k-gemv PRIVATE Q8K_AVX2=${have_avx2} Q8K_VNNI=${have_vnni})
message(STATUS "Q8_K compiled kernels: Scalar, AVX2=${have_avx2}, AVX-VNNI=${have_vnni}")

if(BUILD_TESTING)
    add_executable(test_q8k tests/test_q8k.cpp)
    target_link_libraries(test_q8k PRIVATE q8k::q8k)
    q8k_target(test_q8k)
    set(test_backends scalar avx2 vnni auto)
    if(have_avx2)
        target_sources(test_q8k PRIVATE tests/vnni_model.cpp)
        set_source_files_properties(tests/vnni_model.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flag}")
        target_compile_definitions(test_q8k PRIVATE Q8K_TEST_MODEL=1)
        list(APPEND test_backends vnni_model)
    endif()
    foreach(backend IN LISTS test_backends)
        add_test(NAME q8k_${backend} COMMAND test_q8k ${backend})
        set_tests_properties(q8k_${backend} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

if(Q8K_BUILD_BENCH)
    add_executable(bench_q8k bench/bench_q8k.cpp)
    target_link_libraries(bench_q8k PRIVATE q8k::q8k)
    q8k_target(bench_q8k)
endif()
