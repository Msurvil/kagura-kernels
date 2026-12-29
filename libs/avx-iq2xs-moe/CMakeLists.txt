cmake_minimum_required(VERSION 3.20)
project(avx-iq2xs-moe VERSION 1.0.0 LANGUAGES CXX)

include(CTest)
include(CheckCXXSourceCompiles)
option(IQ2XS_BUILD_BENCH "Build the standalone microbenchmark" ON)
option(IQ2XS_SIMD "Compile supported x86 SIMD backends" ON)
option(IQ2XS_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(avx-iq2xs-moe STATIC src/dispatch.cpp src/expert.cpp src/format.cpp)
add_library(avx_iq2xs::moe ALIAS avx-iq2xs-moe)
target_compile_features(avx-iq2xs-moe PUBLIC cxx_std_20)
target_include_directories(avx-iq2xs-moe PUBLIC include)
set_target_properties(avx-iq2xs-moe PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(avx-iq2xs-moe PRIVATE /W4 /fp:precise /permissive-)
    set(avx2_flags /arch:AVX2)
    set(vnni_flags /arch:AVX2)
else()
    target_compile_options(avx-iq2xs-moe PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    set(avx2_flags -mavx2)
    set(vnni_flags -mavx2 -mavxvnni)
endif()

if(IQ2XS_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|x64|i.86)$")
    target_sources(avx-iq2xs-moe PRIVATE src/avx2.cpp)
    target_compile_definitions(avx-iq2xs-moe PRIVATE IQ2XS_AVX2)
    set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flags}")
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
    check_cxx_source_compiles([=[
        #include <immintrin.h>
        int main() {
            auto v = _mm256_set1_epi8(1);
            return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(v, v, v), 0);
        }
    ]=] IQ2XS_HAS_VNNI_INTRINSIC)
    unset(CMAKE_REQUIRED_FLAGS)
    if(IQ2XS_HAS_VNNI_INTRINSIC)
        target_sources(avx-iq2xs-moe PRIVATE src/avxvnni.cpp)
        target_compile_definitions(avx-iq2xs-moe PRIVATE IQ2XS_AVXVNNI)
        set_source_files_properties(src/avxvnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
    endif()
endif()

if(IQ2XS_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "Combined ASan + UBSan requires GCC or Clang")
    endif()
    target_compile_options(avx-iq2xs-moe PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(avx-iq2xs-moe PUBLIC -fsanitize=address,undefined)
endif()

if(BUILD_TESTING)
    add_executable(test_iq2xs tests/test.cpp)
    target_link_libraries(test_iq2xs PRIVATE avx_iq2xs::moe)
    foreach(test IN ITEMS format quantization validation kernels forward)
        add_test(NAME ${test} COMMAND test_iq2xs ${test})
    endforeach()
endif()

if(IQ2XS_BUILD_BENCH)
    add_executable(bench_iq2xs bench/bench.cpp)
    target_link_libraries(bench_iq2xs PRIVATE avx_iq2xs::moe)
endif()
