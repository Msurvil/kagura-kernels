cmake_minimum_required(VERSION 3.20)
project(train-lr-schedule-checkpoint VERSION 1.0.0 LANGUAGES CXX)

option(TRS_SANITIZE "Enable address and undefined behavior checks" OFF)
option(TRS_BENCHMARK "Build the training microbenchmark" ON)
if(TRS_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "Use GCC or Clang for ASan and UBSan together")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(trs STATIC
    src/schedule.cpp
    src/grad_clip.cpp
    src/checkpoint.cpp
    src/storage.cpp)
add_library(trs::trs ALIAS trs)
target_include_directories(trs PUBLIC include)
target_compile_features(trs PUBLIC cxx_std_20)
set_target_properties(trs PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(trs PRIVATE /W4 /fp:precise)
else()
    target_compile_options(trs PRIVATE -Wall -Wextra -Wpedantic -Wconversion -ffp-contract=off)
endif()

option(TRS_AVX2 "Compile the runtime-dispatched AVX2/FMA kernels on x86" ON)
if(TRS_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|x86|i.86|X86)$"
        AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM")
    target_sources(trs PRIVATE src/avx2.cpp)
    target_compile_definitions(trs PRIVATE TRS_HAS_AVX2=1)
    if(MSVC)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(test schedule boundaries norm clipping codec checkpoint recovery resume allocations)
        add_executable(test_${test} tests/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE trs::trs)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
endif()

if(TRS_BENCHMARK)
    add_executable(lr_ckpt_bench bench/lr_ckpt_bench.cpp)
    target_link_libraries(lr_ckpt_bench PRIVATE trs::trs)
endif()
