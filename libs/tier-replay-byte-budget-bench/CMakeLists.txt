cmake_minimum_required(VERSION 3.20)
project(tier_replay_byte_budget_bench LANGUAGES CXX)

option(TIER_REPLAY_BUILD_TESTS "Build tests" ON)
option(TIER_REPLAY_BUILD_BENCH "Build benchmark" ON)

add_library(tier_replay STATIC
    src/cache.cpp
    src/workload.cpp
    src/report.cpp
)
target_compile_features(tier_replay PUBLIC cxx_std_20)
target_include_directories(tier_replay PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(tier_replay PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(tier_replay PRIVATE /W4 /permissive-)
else()
    target_compile_options(tier_replay PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(TIER_REPLAY_BUILD_TESTS)
    enable_testing()
    set(TEST_SOURCES
        test_policies
        test_belady
        test_workloads
        test_metrics
        test_determinism
        test_allocations
        test_boundaries
        test_reports
    )
    foreach(test_name IN LISTS TEST_SOURCES)
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE tier_replay)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()

if(TIER_REPLAY_BUILD_BENCH)
    add_executable(tier_replay_bench bench/throughput.cpp)
    target_link_libraries(tier_replay_bench PRIVATE tier_replay)
endif()
