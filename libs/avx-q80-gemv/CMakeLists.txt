# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(avx-q80-gemv VERSION 1.0.0 LANGUAGES CXX)

option(Q80_ENABLE_SIMD "Build x86 AVX2 and AVX-VNNI kernels where supported" ON)
option(Q80_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(Q80_BUILD_BENCHMARK "Build bench_q80_gemv" ON)
include(CTest)

function(q80_configure target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                               -Wshadow -ffp-contract=off)
    endif()
    if(Q80_SANITIZE)
        if(MSVC)
            message(FATAL_ERROR "The combined ASan/UBSan build requires GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=all
                               -fno-omit-frame-pointer)
        target_link_options(${target} PUBLIC -fsanitize=address,undefined)
    endif()
endfunction()

add_library(avx-q80-gemv STATIC src/dispatch.cpp src/scalar.cpp)
add_library(q80::gemv ALIAS avx-q80-gemv)
target_include_directories(avx-q80-gemv PUBLIC include)
q80_configure(avx-q80-gemv)

if(Q80_ENABLE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|i.86|x86)$")
    if(MSVC)
        set(q80_avx2 /arch:AVX2)
        set(q80_vnni /arch:AVX2)
        set(q80_dpbusd _mm256_dpbusd_avx_epi32)
    else()
        set(q80_avx2 -mavx2)
        set(q80_vnni -mavx2 -mavxvnni)
        set(q80_dpbusd _mm256_dpbusd_epi32)
    endif()
    target_sources(avx-q80-gemv PRIVATE src/avx2.cpp)
    target_compile_definitions(avx-q80-gemv PRIVATE Q80_AVX2)
    set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${q80_avx2}")

    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${q80_vnni})
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            auto z = _mm256_setzero_si256();
            auto v = ${q80_dpbusd}(z, z, z);
            return _mm256_extract_epi32(v, 0);
        }" Q80_HAS_VNNI_INTRINSIC)
    cmake_pop_check_state()
    if(Q80_HAS_VNNI_INTRINSIC)
        target_sources(avx-q80-gemv PRIVATE src/vnni.cpp)
        target_compile_definitions(avx-q80-gemv PRIVATE Q80_VNNI)
        set_source_files_properties(src/vnni.cpp PROPERTIES COMPILE_OPTIONS "${q80_vnni}")
    endif()
endif()

if(BUILD_TESTING)
    add_executable(test_q80 tests/test_q80.cpp)
    target_link_libraries(test_q80 PRIVATE q80::gemv)
    q80_configure(test_q80)
    foreach(backend Auto Scalar AVX2 AVX-VNNI)
        add_test(NAME q80.${backend} COMMAND test_q80 ${backend})
        set_tests_properties(q80.${backend} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    if(CMAKE_NM AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(NAME q80.no_allocator_references COMMAND ${CMAKE_COMMAND}
                 "-DNM=${CMAKE_NM}" "-DARCHIVE=$<TARGET_FILE:avx-q80-gemv>"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/no_alloc.cmake")
    endif()
endif()

if(Q80_BUILD_BENCHMARK)
    add_executable(bench_q80_gemv bench/bench_q80_gemv.cpp)
    target_link_libraries(bench_q80_gemv PRIVATE q80::gemv)
    q80_configure(bench_q80_gemv)
endif()
