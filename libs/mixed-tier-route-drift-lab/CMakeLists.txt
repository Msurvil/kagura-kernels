cmake_minimum_required(VERSION 3.20)
project(mixed-tier-route-drift-lab VERSION 1.0.0 LANGUAGES CXX)

option(ROUTE_DRIFT_ENABLE_AVX2 "Build the runtime-dispatched AVX2 kernels on x86" ON)
option(ROUTE_DRIFT_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(ROUTE_DRIFT_BUILD_BENCH "Build the routing benchmark" ON)

if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(ROUTE_DRIFT_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "The combined sanitizer build needs GCC or Clang on Unix")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(route_drift STATIC
    src/routing.cpp
    src/metrics.cpp
    src/tracker.cpp
    src/synthetic.cpp
    src/report.cpp)
target_compile_features(route_drift PUBLIC cxx_std_20)
target_include_directories(route_drift PUBLIC include)
set_target_properties(route_drift PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(route_drift PRIVATE /W4 /permissive-)
else()
    target_compile_options(route_drift PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(ROUTE_DRIFT_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i.86)$")
    target_sources(route_drift PRIVATE src/avx2.cpp)
    target_compile_definitions(route_drift PRIVATE ROUTE_DRIFT_HAS_AVX2)
    if(MSVC)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(test IN ITEMS routing metrics kernels tracker synthetic reports boundaries allocations)
        add_executable(test_${test} tests/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE route_drift)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
endif()

if(ROUTE_DRIFT_BUILD_BENCH)
    add_executable(route_drift_bench bench/route_drift_bench.cpp)
    target_link_libraries(route_drift_bench PRIVATE route_drift)
endif()
