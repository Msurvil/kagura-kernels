cmake_minimum_required(VERSION 3.20)
project(serve-replay-chaos-fuzzer VERSION 1.0.0 LANGUAGES CXX)

option(CHAOS_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(CHAOS_BENCHMARK "Build the workload benchmark" ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/W4 /permissive- /Zc:__cplusplus)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()
if(CHAOS_SANITIZE)
  if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "CHAOS_SANITIZE requires GCC or Clang on Linux")
  endif()
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(chaos STATIC
  src/scenario.cpp
  src/protocol.cpp
  src/server.cpp
  src/replay.cpp
)
target_compile_features(chaos PUBLIC cxx_std_20)
target_include_directories(chaos PUBLIC include)

add_executable(serve-replay-chaos-fuzzer app/main.cpp)
target_link_libraries(serve-replay-chaos-fuzzer PRIVATE chaos)

include(CTest)
if(BUILD_TESTING)
  foreach(test IN ITEMS generator protocol streaming invariants shrink json parity allocations boundaries)
    add_executable(test_${test} tests/test_${test}.cpp)
    target_link_libraries(test_${test} PRIVATE chaos)
    add_test(NAME ${test} COMMAND test_${test})
  endforeach()
endif()

if(CHAOS_BENCHMARK)
  add_executable(chaos_fuzzer_bench bench/chaos_fuzzer_bench.cpp)
  target_link_libraries(chaos_fuzzer_bench PRIVATE chaos)
endif()
