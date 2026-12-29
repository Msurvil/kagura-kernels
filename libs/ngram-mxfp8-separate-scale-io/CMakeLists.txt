cmake_minimum_required(VERSION 3.20)
project(ngram-mxfp8-separate-scale-io LANGUAGES CXX)

option(NGRAM_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
option(NGRAM_BUILD_BENCHMARK "Build the separate-scale benchmark" ON)

set(CMAKE_CXX_EXTENSIONS OFF)
if(NGRAM_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "NGRAM_SANITIZERS requires GCC or Clang on a POSIX host")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
                        -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(ngram_mxfp8
    src/layout.cpp
    src/planner.cpp
    src/decoder.cpp
    src/block_file.cpp
    src/reader.cpp)
target_compile_features(ngram_mxfp8 PUBLIC cxx_std_20)
target_include_directories(ngram_mxfp8 PUBLIC include)
if(MSVC)
    target_compile_options(ngram_mxfp8 PRIVATE /W4 /permissive-)
else()
    target_compile_options(ngram_mxfp8 PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_definitions(ngram_mxfp8 PRIVATE _FILE_OFFSET_BITS=64)
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(name IN ITEMS layout planner decoder loader parity integrity files allocations)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE ngram_mxfp8)
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
endif()

if(NGRAM_BUILD_BENCHMARK)
    add_executable(separate_scale_bench bench/separate_scale_bench.cpp)
    target_link_libraries(separate_scale_bench PRIVATE ngram_mxfp8)
endif()
