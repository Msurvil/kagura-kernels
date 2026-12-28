# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.16)
project(ring-arena-allocator VERSION 1.0.0 LANGUAGES CXX)

add_library(ring_arena INTERFACE)
add_library(ring_arena::ring_arena ALIAS ring_arena)
target_compile_features(ring_arena INTERFACE cxx_std_20)
target_include_directories(ring_arena INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Leave the parent project's testing, compiler and sanitizer options alone.
if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    return()
endif()

include(CTest)
option(RING_ARENA_SANITIZERS "Instrument tests and benchmark with ASan and UBSan" OFF)
set(CMAKE_CXX_EXTENSIONS OFF)

function(ring_arena_executable target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE ring_arena::ring_arena)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    if(RING_ARENA_SANITIZERS)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "The combined ASan + UBSan build requires GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
            -fno-sanitize-recover=all -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

if(BUILD_TESTING)
    ring_arena_executable(arena_tests tests/arena_tests.cpp)
    foreach(suite alignment marks ring slab redzones boundaries differential)
        add_test(NAME ${suite} COMMAND arena_tests ${suite})
    endforeach()
endif()
ring_arena_executable(bench_arena bench/bench_arena.cpp)
