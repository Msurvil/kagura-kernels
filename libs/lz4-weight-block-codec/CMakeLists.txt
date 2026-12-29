cmake_minimum_required(VERSION 3.20)
project(lz4-weight-block-codec VERSION 1.0.0 LANGUAGES CXX)

option(LZ4_WEIGHT_ENABLE_AVX2 "Build the runtime-dispatched AVX2 kernels on x86" ON)
option(LZ4_WEIGHT_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(LZ4_WEIGHT_BUILD_BENCH "Build the codec microbenchmark" ON)

function(codec_build_settings target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                               -Wsign-conversion -Wshadow)
    endif()
    if(LZ4_WEIGHT_SANITIZE)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "The combined ASan/UBSan build needs GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                               -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PUBLIC -fsanitize=address,undefined)
    endif()
endfunction()

add_library(lz4_weight_block_codec STATIC src/block.cpp src/shuffle.cpp src/slab.cpp)
add_library(lz4_weight::codec ALIAS lz4_weight_block_codec)
target_include_directories(lz4_weight_block_codec PUBLIC include)
target_compile_features(lz4_weight_block_codec PUBLIC cxx_std_20)
codec_build_settings(lz4_weight_block_codec)

# Keep all AVX instructions out of the baseline translation units.
if(LZ4_WEIGHT_ENABLE_AVX2)
    include(CheckCXXSourceCompiles)
    if(MSVC)
        set(avx2_flag /arch:AVX2)
    else()
        set(avx2_flag -mavx2)
    endif()
    set(previous_flags "${CMAKE_REQUIRED_FLAGS}")
    string(APPEND CMAKE_REQUIRED_FLAGS " ${avx2_flag}")
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256i x = _mm256_set1_epi32(1);
            return _mm256_extract_epi32(_mm256_add_epi32(x, x), 0);
        }" LZ4_WEIGHT_HAS_AVX2_COMPILER)
    set(CMAKE_REQUIRED_FLAGS "${previous_flags}")
    if(LZ4_WEIGHT_HAS_AVX2_COMPILER)
        target_sources(lz4_weight_block_codec PRIVATE src/shuffle_avx2.cpp)
        set_source_files_properties(src/shuffle_avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flag}")
        target_compile_definitions(lz4_weight_block_codec PRIVATE LZ4_WEIGHT_HAS_AVX2=1)
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(codec_tests tests/codec_tests.cpp)
    target_link_libraries(codec_tests PRIVATE lz4_weight::codec)
    codec_build_settings(codec_tests)
    foreach(test_name IN ITEMS block malformed shuffle slab fuzz ratio)
        add_test(NAME ${test_name} COMMAND codec_tests ${test_name})
    endforeach()
    set_tests_properties(fuzz PROPERTIES TIMEOUT 2)
endif()

if(LZ4_WEIGHT_BUILD_BENCH)
    add_executable(bench_lz4_codec bench/bench_lz4_codec.cpp)
    target_link_libraries(bench_lz4_codec PRIVATE lz4_weight::codec)
    codec_build_settings(bench_lz4_codec)
endif()
