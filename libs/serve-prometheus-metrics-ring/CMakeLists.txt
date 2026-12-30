cmake_minimum_required(VERSION 3.20)
project(serve-prometheus-metrics-ring LANGUAGES CXX)

option(PROM_METRICS_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(PROM_METRICS_BENCHMARK "Build the telemetry benchmark" ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(PROM_METRICS_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "The combined sanitizer build requires GCC or Clang on Linux")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(prom_metrics
    src/atomic.cpp
    src/registry.cpp
    src/text.cpp
    src/recent.cpp
    src/inference.cpp)
add_library(prom_metrics::prom_metrics ALIAS prom_metrics)
target_compile_features(prom_metrics PUBLIC cxx_std_20)
target_include_directories(prom_metrics PUBLIC include)
if(MSVC)
    target_compile_options(prom_metrics PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(prom_metrics PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

include(CTest)
if(BUILD_TESTING OR PROM_METRICS_BENCHMARK)
    find_package(Threads REQUIRED)
endif()
if(BUILD_TESTING)
    foreach(suite atomic histogram registry exposition conformance recent inference concurrency allocations parity)
        add_executable(test_${suite} tests/test_${suite}.cpp)
        target_link_libraries(test_${suite} PRIVATE prom_metrics Threads::Threads)
        add_test(NAME ${suite} COMMAND test_${suite})
    endforeach()
endif()
if(PROM_METRICS_BENCHMARK)
    add_executable(prom_metrics_bench bench/prom_metrics_bench.cpp)
    target_link_libraries(prom_metrics_bench PRIVATE prom_metrics Threads::Threads)
endif()
