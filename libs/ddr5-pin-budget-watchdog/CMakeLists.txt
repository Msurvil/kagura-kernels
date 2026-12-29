cmake_minimum_required(VERSION 3.21)
project(ddr5-pin-budget-watchdog VERSION 1.0.0 LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
option(DDR5_BUILD_BENCHMARKS "Build the admission microbenchmark" ${PROJECT_IS_TOP_LEVEL})
find_package(Threads REQUIRED)

function(ddr5_target target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

add_library(ddr5-pin-budget-watchdog STATIC src/watchdog.cpp src/platform.cpp)
add_library(ddr5::pin_budget ALIAS ddr5-pin-budget-watchdog)
target_compile_features(ddr5-pin-budget-watchdog PUBLIC cxx_std_20)
target_include_directories(ddr5-pin-budget-watchdog PUBLIC include)
target_link_libraries(ddr5-pin-budget-watchdog PUBLIC Threads::Threads)
ddr5_target(ddr5-pin-budget-watchdog)

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_executable(watchdog_tests tests/test_watchdog.cpp)
    target_include_directories(watchdog_tests PRIVATE src)
    target_link_libraries(watchdog_tests PRIVATE ddr5::pin_budget)
    ddr5_target(watchdog_tests)
    foreach(case IN ITEMS
            ratio_boundary free_floor hysteresis sample_changes invalid_limits
            large_counters ratio_parity lease_lifetime mixed_workload concurrent_admission
            concurrent_refresh probe_expiry meminfo system_probe host_buffers)
        add_test(NAME ${case} COMMAND watchdog_tests ${case})
        set_tests_properties(${case} PROPERTIES TIMEOUT 30)
    endforeach()

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(os_failures tests/os_failures.cpp)
        target_link_libraries(os_failures PRIVATE ddr5::pin_budget)
        target_link_options(os_failures PRIVATE
            -Wl,--wrap=mmap -Wl,--wrap=mmap64 -Wl,--wrap=mlock -Wl,--wrap=munmap)
        ddr5_target(os_failures)
        add_test(NAME os_failure_cleanup COMMAND os_failures)
    endif()

    add_executable(allocation_audit tests/allocation_audit.cpp)
    target_link_libraries(allocation_audit PRIVATE ddr5::pin_budget)
    ddr5_target(allocation_audit)
    add_test(NAME zero_alloc_hot_path COMMAND allocation_audit)
endif()

if(DDR5_BUILD_BENCHMARKS)
    add_executable(admission_bench bench/admission.cpp)
    target_link_libraries(admission_bench PRIVATE ddr5::pin_budget)
    ddr5_target(admission_bench)
endif()
