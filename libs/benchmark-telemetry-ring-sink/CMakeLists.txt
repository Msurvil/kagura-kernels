cmake_minimum_required(VERSION 3.20)
project(benchmark-telemetry-ring-sink VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
    add_compile_options(/W4 /permissive- /utf-8)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

option(TELEMETRY_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(TELEMETRY_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "TELEMETRY_SANITIZERS requires GCC or Clang")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
                        -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

find_package(Threads REQUIRED)
add_library(telemetry src/histogram.cpp src/snapshot.cpp src/diff.cpp src/sink.cpp src/files.cpp)
target_include_directories(telemetry PUBLIC include)
target_compile_features(telemetry PUBLIC cxx_std_20)
target_link_libraries(telemetry PUBLIC Threads::Threads)

add_executable(telemetry_diff src/main.cpp)
target_link_libraries(telemetry_diff PRIVATE telemetry)

add_executable(bench_telemetry_ring bench/bench_telemetry_ring.cpp)
target_link_libraries(bench_telemetry_ring PRIVATE telemetry)

add_executable(telemetry_example examples/collect.cpp)
target_link_libraries(telemetry_example PRIVATE telemetry)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
