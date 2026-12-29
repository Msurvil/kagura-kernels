cmake_minimum_required(VERSION 3.20)
project(win-nvme-qd-adaptive-splitter LANGUAGES CXX)

option(NVME_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(NVME_BUILD_BENCH "Build the deterministic planner benchmark" ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NVME_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "NVME_SANITIZE requires GCC or Clang and ASan + UBSan runtimes")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(nvme_splitter STATIC
    src/plan.cpp
    src/controller.cpp
    src/model.cpp
    src/reader.cpp)
add_library(nvme::splitter ALIAS nvme_splitter)
target_compile_features(nvme_splitter PUBLIC cxx_std_20)
target_include_directories(nvme_splitter PUBLIC include)
if(MSVC)
    target_compile_options(nvme_splitter PRIVATE /W4 /permissive-)
else()
    target_compile_options(nvme_splitter PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()
if(NOT WIN32)
    target_compile_definitions(nvme_splitter PRIVATE _FILE_OFFSET_BITS=64)
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(test IN ITEMS plan boundaries coverage reader controller model convergence allocations)
        add_executable(test_${test} tests/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE nvme::splitter)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
endif()

if(NVME_BUILD_BENCH)
    add_executable(qd_splitter_bench bench/qd_splitter_bench.cpp)
    target_link_libraries(qd_splitter_bench PRIVATE nvme::splitter)
endif()
