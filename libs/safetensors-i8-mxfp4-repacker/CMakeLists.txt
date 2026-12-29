cmake_minimum_required(VERSION 3.20)
project(safetensors-i8-mxfp4-repacker VERSION 1.0.0 LANGUAGES CXX)

option(MXFP4_AVX2 "Build runtime-dispatched x86 AVX2 kernels" ON)
option(MXFP4_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(MXFP4_BENCH "Build the in-memory benchmark" ON)
include(CTest)

set(CMAKE_CXX_EXTENSIONS OFF)
if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MXFP4_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "MXFP4_SANITIZE requires a GCC or Clang Unix-style driver")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(mxfp4 STATIC
    src/io.cpp
    src/codec.cpp
    src/safetensors.cpp
    src/repacker.cpp)
target_compile_features(mxfp4 PUBLIC cxx_std_20)
target_include_directories(mxfp4 PUBLIC include)
if(MSVC)
    target_compile_options(mxfp4 PRIVATE /W4 /permissive-)
else()
    target_compile_options(mxfp4 PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

if(MXFP4_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i.86)$"
        AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM")
    target_sources(mxfp4 PRIVATE src/avx2.cpp)
    target_compile_definitions(mxfp4 PRIVATE MXFP4_HAVE_AVX2)
    if(MSVC)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
    endif()
endif()

add_executable(safetensors-i8-mxfp4-repacker src/main.cpp)
target_link_libraries(safetensors-i8-mxfp4-repacker PRIVATE mxfp4)

if(BUILD_TESTING)
    foreach(test codec header malformed repack boundaries allocations files)
        add_executable(test_${test} tests/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE mxfp4)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
    add_test(NAME cli COMMAND ${CMAKE_COMMAND}
        -DREPACKER=$<TARGET_FILE:safetensors-i8-mxfp4-repacker>
        -DFIXTURE=$<TARGET_FILE:test_files> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.cmake)
endif()
if(MXFP4_BENCH)
    add_executable(repack_bench bench/repack_bench.cpp)
    target_link_libraries(repack_bench PRIVATE mxfp4)
endif()
