# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(avx-tq1-ternary-gemv VERSION 1.0.0 LANGUAGES CXX)

include(CTest)
include(CheckCXXSourceCompiles)
option(TQ1_ENABLE_SIMD "Build supported x86 SIMD kernels" ON)
option(TQ1_BUILD_BENCHMARK "Build bench_tq1" ON)
option(TQ1_SANITIZE "Enable ASan and UBSan with GCC/Clang" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

function(tq1_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                               -Wshadow -ffp-contract=off)
    endif()
    if(TQ1_SANITIZE)
        if(MSVC)
            message(FATAL_ERROR "TQ1_SANITIZE requires GCC or Clang with ASan and UBSan")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                               -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

add_library(tq1 STATIC src/packing.cpp src/dispatch.cpp src/scalar.cpp)
add_library(tq1::tq1 ALIAS tq1)
target_include_directories(tq1 PUBLIC include)
target_compile_features(tq1 PUBLIC cxx_std_20)
tq1_options(tq1)

# Keep the dispatcher and scalar fallback at the toolchain's baseline ISA.
if(TQ1_ENABLE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i.86|X86_64)$")
    if(MSVC)
        set(avx2_flags /arch:AVX2)
        set(vnni_flags /arch:AVX2)
    else()
        set(avx2_flags -mavx2 -mpopcnt)
        set(vnni_flags ${avx2_flags} -mavxvnni)
    endif()
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${avx2_flags})
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            auto a = _mm256_set1_epi8(1);
            return _mm256_movemask_epi8(_mm256_sign_epi8(a, a));
        }" TQ1_COMPILER_AVX2)
    if(TQ1_COMPILER_AVX2)
        target_sources(tq1 PRIVATE src/avx2.cpp)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flags}")
        target_compile_definitions(tq1 PRIVATE TQ1_HAVE_AVX2)

        string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                auto a = _mm256_set1_epi8(1);
                return _mm256_movemask_epi8(_mm256_dpbusd_avx_epi32(a, a, a));
            }" TQ1_COMPILER_AVXVNNI)
        if(TQ1_COMPILER_AVXVNNI)
            target_sources(tq1 PRIVATE src/avx_vnni.cpp)
            set_source_files_properties(src/avx_vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
            target_compile_definitions(tq1 PRIVATE TQ1_HAVE_AVXVNNI)
        endif()
    endif()
    unset(CMAKE_REQUIRED_FLAGS)
endif()

if(BUILD_TESTING)
    add_executable(test_tq1 tests/test_tq1.cpp)
    target_link_libraries(test_tq1 PRIVATE tq1::tq1)
    tq1_options(test_tq1)
    foreach(suite IN ITEMS packing quantizer dispatch Scalar Auto AVX2 AVX-VNNI)
        add_test(NAME tq1.${suite} COMMAND test_tq1 ${suite})
    endforeach()
    set_tests_properties(tq1.AVX2 tq1.AVX-VNNI PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TQ1_BUILD_BENCHMARK)
    add_executable(bench_tq1 bench/bench_tq1.cpp)
    target_link_libraries(bench_tq1 PRIVATE tq1::tq1)
    tq1_options(bench_tq1)
endif()
