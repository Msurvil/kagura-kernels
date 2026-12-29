# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(sliding_window_kv_ring VERSION 1.0.0 LANGUAGES CXX)

add_library(swa_ring INTERFACE)
add_library(swa::ring ALIAS swa_ring)
target_include_directories(swa_ring INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(swa_ring INTERFACE cxx_std_20)

if(NOT PROJECT_IS_TOP_LEVEL)
    return()
endif()

include(CTest)
option(SWA_BUILD_BENCHMARK "Build bench_swa_ring" ON)
option(SWA_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(CMAKE_CXX_EXTENSIONS OFF)

function(swa_executable target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE swa::ring)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow)
    endif()
    if(SWA_SANITIZERS)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "SWA_SANITIZERS requires GCC or Clang with ASan and UBSan")
        endif()
        target_compile_options(${target} PRIVATE
            -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

if(BUILD_TESTING)
    swa_executable(test_swa_ring tests/test_ring.cpp)
    foreach(test IN ITEMS pre_wrap exact_wrap multi_wrap sinks zero_accept partial_accept
                          full_accept nested_reject invalid_config fuzz)
        add_test(NAME ${test} COMMAND test_swa_ring ${test})
    endforeach()
endif()

if(SWA_BUILD_BENCHMARK)
    swa_executable(bench_swa_ring bench/bench_swa_ring.cpp)
endif()
