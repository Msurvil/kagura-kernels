cmake_minimum_required(VERSION 3.21)
project(vnni-q80-avx2-lmhead-offload VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    add_compile_options(/W4 /fp:precise)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

find_package(Threads REQUIRED)
add_library(lmhead STATIC
    src/projector.cpp src/dispatch.cpp src/scalar.cpp
    src/avx2.cpp src/vnni.cpp)
add_library(lmhead::lmhead ALIAS lmhead)
target_compile_features(lmhead PUBLIC cxx_std_20)
target_include_directories(lmhead PUBLIC include)
target_link_libraries(lmhead PRIVATE Threads::Threads)
if(MSVC)
    set_source_files_properties(src/avx2.cpp src/vnni.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    set_source_files_properties(src/avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(src/vnni.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mavxvnni")
endif()

option(LMHEAD_BUILD_BENCH "Build the latency benchmark" ${PROJECT_IS_TOP_LEVEL})
if(LMHEAD_BUILD_BENCH)
    add_executable(lmhead_bench bench/bench.cpp)
    target_link_libraries(lmhead_bench PRIVATE lmhead::lmhead)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_executable(lmhead_tests tests/tests.cpp tests/allocations.cpp)
    target_link_libraries(lmhead_tests PRIVATE lmhead::lmhead Threads::Threads)
    foreach(test IN ITEMS formats dispatch shapes q8_float bf16_float q8_pair
            ties normalization non_finite threading allocations full_vocab max_shape)
        add_test(NAME ${test} COMMAND lmhead_tests ${test})
    endforeach()
endif()
