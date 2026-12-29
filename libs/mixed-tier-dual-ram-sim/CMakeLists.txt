cmake_minimum_required(VERSION 3.20)
project(mixed-tier-dual-ram-sim LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(dualram STATIC
    src/router.cpp
    src/sweep.cpp
    src/workload.cpp
    src/table.cpp)
add_library(dualram::dualram ALIAS dualram)
target_include_directories(dualram PUBLIC include)
target_compile_features(dualram PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(dualram PRIVATE /W4 /permissive-)
    target_compile_definitions(dualram PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(dualram PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

option(DUALRAM_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
if(DUALRAM_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "DUALRAM_SANITIZE requires a GCC or Clang driver")
    endif()
    target_compile_options(dualram PUBLIC -fsanitize=address,undefined
        -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
    target_link_options(dualram PUBLIC -fsanitize=address,undefined)
endif()

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        foreach(name IN ITEMS routing policies budgets parity allocations sweep workloads table)
            add_executable(test_${name} tests/test_${name}.cpp)
            target_link_libraries(test_${name} PRIVATE dualram::dualram)
            add_test(NAME ${name} COMMAND test_${name})
        endforeach()
    endif()
    add_executable(dualram_bench bench/benchmark.cpp)
    target_link_libraries(dualram_bench PRIVATE dualram::dualram)
endif()
