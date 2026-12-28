# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(avx-iq2xxs-moe VERSION 1.0.0 LANGUAGES CXX)

option(IQ2XXS_AVX2 "Build AVX2 kernels when supported by the compiler" ON)
option(IQ2XXS_VNNI "Build AVX-VNNI kernels when supported by the compiler" ON)
option(IQ2XXS_BENCH "Build the single-thread benchmark" ${PROJECT_IS_TOP_LEVEL})
option(IQ2XXS_SANITIZE "Instrument with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(CMAKE_CXX_EXTENSIONS OFF)
add_library(iq2xxs STATIC src/api.cpp src/dispatch.cpp src/format.cpp src/scalar.cpp)
add_library(iq2xxs::iq2xxs ALIAS iq2xxs)
target_include_directories(iq2xxs PUBLIC include)
target_compile_features(iq2xxs PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(iq2xxs PRIVATE /W4 /fp:strict /permissive-)
else()
    target_compile_options(iq2xxs PRIVATE -Wall -Wextra -Wpedantic -Wconversion -ffp-contract=off)
endif()

if(IQ2XXS_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "Use GCC or Clang for ASan + UBSan")
    endif()
    target_compile_options(iq2xxs PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer
                                          -fno-sanitize-recover=all)
    target_link_options(iq2xxs PUBLIC -fsanitize=address,undefined)
endif()

include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
if(IQ2XXS_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i.86|x86)$")
    if(MSVC)
        set(avx2_flags /arch:AVX2)
        set(vnni_flags /arch:AVX2)
    else()
        set(avx2_flags -mavx2)
        set(vnni_flags -mavx2 -mavxvnni)
    endif()
    cmake_push_check_state(RESET)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${avx2_flags})
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256i x = _mm256_set1_epi8(1);
            return _mm256_extract_epi32(_mm256_maddubs_epi16(x, x), 0);
        }" IQ2XXS_COMPILER_AVX2)
    if(IQ2XXS_COMPILER_AVX2)
        target_sources(iq2xxs PRIVATE src/avx2.cpp)
        target_compile_definitions(iq2xxs PRIVATE IQ2XXS_HAS_AVX2)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flags}")

        if(IQ2XXS_VNNI)
            string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
            check_cxx_source_compiles("
                #include <immintrin.h>
                int main() {
                    __m256i x = _mm256_set1_epi8(1);
                    return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(x, x, x), 0);
                }" IQ2XXS_COMPILER_VNNI)
            if(IQ2XXS_COMPILER_VNNI)
                target_sources(iq2xxs PRIVATE src/vnni.cpp)
                target_compile_definitions(iq2xxs PRIVATE IQ2XXS_HAS_VNNI)
                set_source_files_properties(src/vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
            endif()
        endif()
    endif()
    cmake_pop_check_state()
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_executable(test_iq2xxs tests/test.cpp)
    target_include_directories(test_iq2xxs PRIVATE src support)
    target_link_libraries(test_iq2xxs PRIVATE iq2xxs)
    foreach(suite format views kernels expert)
        add_test(NAME iq2xxs_${suite} COMMAND test_iq2xxs ${suite})
    endforeach()
endif()
if(IQ2XXS_BENCH)
    add_executable(bench_iq2xxs bench/bench.cpp)
    target_include_directories(bench_iq2xxs PRIVATE support)
    target_link_libraries(bench_iq2xxs PRIVATE iq2xxs)
endif()
