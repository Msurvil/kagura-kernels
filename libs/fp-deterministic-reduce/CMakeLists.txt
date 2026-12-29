cmake_minimum_required(VERSION 3.20)
project(fp_deterministic_reduce VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
add_library(fp_deterministic_reduce STATIC src/reduce.cpp)
add_library(fp_reduce::fp_reduce ALIAS fp_deterministic_reduce)
target_compile_features(fp_deterministic_reduce PUBLIC cxx_std_20)
target_include_directories(fp_deterministic_reduce PUBLIC include)
target_link_libraries(fp_deterministic_reduce PRIVATE Threads::Threads)

# Keep dispatch, scalar kernels and the public interface baseline-safe.
option(FP_REDUCE_ENABLE_AVX2 "Build the optional x86 AVX2/FMA backend" ON)
if(FP_REDUCE_ENABLE_AVX2 AND
   (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|X86_64|amd64|AMD64|i.86|x86)$" OR
    MSVC_CXX_ARCHITECTURE_ID MATCHES "^(X86|x64)$") AND
   NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm" AND
   NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM")
    target_sources(fp_deterministic_reduce PRIVATE src/avx2.cpp)
    target_compile_definitions(fp_deterministic_reduce PRIVATE FP_REDUCE_HAS_AVX2)
    if(MSVC)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        if(CMAKE_SIZEOF_VOID_P EQUAL 4)
            target_compile_options(fp_deterministic_reduce PRIVATE -msse2 -mfpmath=sse)
        endif()
    endif()
endif()

function(fp_reduce_compile_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /fp:strict)
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wshadow
            -fno-fast-math -ffp-contract=off)
    endif()
endfunction()
fp_reduce_compile_options(fp_deterministic_reduce)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(test_det_reduce tests/test_reduce.cpp)
        target_link_libraries(test_det_reduce PRIVATE fp_reduce::fp_reduce)
        fp_reduce_compile_options(test_det_reduce)
        foreach(suite cancellation identity special inference)
            add_test(NAME ${suite} COMMAND test_det_reduce ${suite})
        endforeach()
    endif()

    add_executable(bench_det_reduce bench/bench_det_reduce.cpp)
    target_link_libraries(bench_det_reduce PRIVATE fp_reduce::fp_reduce)
    fp_reduce_compile_options(bench_det_reduce)
endif()
