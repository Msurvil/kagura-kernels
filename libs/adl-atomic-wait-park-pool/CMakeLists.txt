cmake_minimum_required(VERSION 3.21)
project(adl-atomic-wait-park-pool VERSION 1.0.0 LANGUAGES CXX)

option(ADL_PARK_BUILD_TESTS "Build the pool tests" ${PROJECT_IS_TOP_LEVEL})
option(ADL_PARK_BUILD_BENCH "Build the latency benchmark" ${PROJECT_IS_TOP_LEVEL})
option(ADL_PARK_SANITIZE "Enable AddressSanitizer and UBSan (GCC or Clang)" OFF)

find_package(Threads REQUIRED)

function(adl_park_configure target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(ADL_PARK_SANITIZE)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "ADL_PARK_SANITIZE requires GCC or Clang with ASan and UBSan")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
            -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PUBLIC -fsanitize=address,undefined)
    endif()
endfunction()

add_library(adl_atomic_wait_park_pool STATIC
    src/atomic_wait_park_pool.cpp
    src/spin.cpp)
add_library(adl::atomic_wait_park_pool ALIAS adl_atomic_wait_park_pool)
target_include_directories(adl_atomic_wait_park_pool PUBLIC include)
target_compile_features(adl_atomic_wait_park_pool PUBLIC cxx_std_20)
target_link_libraries(adl_atomic_wait_park_pool PUBLIC Threads::Threads)
adl_park_configure(adl_atomic_wait_park_pool)

if(ADL_PARK_BUILD_TESTS)
    enable_testing()
    add_executable(pool_tests tests/test_pool.cpp)
    target_link_libraries(pool_tests PRIVATE adl::atomic_wait_park_pool)
    adl_park_configure(pool_tests)
    foreach(case IN ITEMS lifecycle round_errors broadcast callables exceptions
            overlapping_calls spin_modes bounded_idle shutdown parked_100k
            rounds_100k mixed_100k)
        add_test(NAME ${case} COMMAND pool_tests ${case})
        set_tests_properties(${case} PROPERTIES TIMEOUT 120)
    endforeach()
    add_executable(pool_allocations tests/allocations.cpp)
    target_link_libraries(pool_allocations PRIVATE adl::atomic_wait_park_pool)
    adl_park_configure(pool_allocations)
    add_test(NAME zero_alloc_hot_path COMMAND pool_allocations)
    set_tests_properties(zero_alloc_hot_path PROPERTIES TIMEOUT 60)
endif()

if(ADL_PARK_BUILD_BENCH)
    add_executable(pool_bench bench/latency.cpp)
    target_link_libraries(pool_bench PRIVATE adl::atomic_wait_park_pool)
    adl_park_configure(pool_bench)
endif()
