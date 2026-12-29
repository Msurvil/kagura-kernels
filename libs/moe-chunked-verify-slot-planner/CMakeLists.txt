cmake_minimum_required(VERSION 3.16)
project(moe-chunked-verify-slot-planner VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
option(MOE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(MOE_BUILD_BENCHMARK "Build the slot planner microbenchmark" ON)

function(moe_configure target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(MOE_SANITIZERS)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "The combined ASan/UBSan build requires GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

add_library(moe_chunked_slot_planner STATIC
    src/chunked_slot_planner.cpp
    src/reclaim.cpp)
target_compile_features(moe_chunked_slot_planner PUBLIC cxx_std_20)
target_include_directories(moe_chunked_slot_planner PUBLIC include)
moe_configure(moe_chunked_slot_planner)

include(CTest)
if(BUILD_TESTING)
    add_executable(planner_tests tests/planner_tests.cpp)
    target_link_libraries(planner_tests PRIVATE moe_chunked_slot_planner)
    moe_configure(planner_tests)
    foreach(test_case IN ITEMS
            all_cold mixed_placement duplicates pinned_boundary all_pinned
            no_dynamic_slots lru_replay large_cache sparse_ids invalid_inputs
            reclaim_sweep capacity_threshold invalid_trace fuzz_100000)
        add_test(NAME ${test_case} COMMAND planner_tests ${test_case})
    endforeach()

    add_executable(allocation_audit tests/allocation_audit.cpp)
    target_link_libraries(allocation_audit PRIVATE moe_chunked_slot_planner)
    moe_configure(allocation_audit)
    add_test(NAME zero_allocations COMMAND allocation_audit)
endif()

if(MOE_BUILD_BENCHMARK)
    add_executable(bench_chunked_slot_planner bench/bench_chunked_slot_planner.cpp)
    target_link_libraries(bench_chunked_slot_planner PRIVATE moe_chunked_slot_planner)
    moe_configure(bench_chunked_slot_planner)
endif()
