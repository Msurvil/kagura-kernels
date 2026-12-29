cmake_minimum_required(VERSION 3.20)
project(moe_multi_layer_lookahead_markov VERSION 0.1.0 LANGUAGES CXX)

option(MOE_ENABLE_AVX2 "Enable AVX2 low-rank dot products" OFF)
option(MOE_BUILD_TESTS "Build the CTest suite" ON)
option(MOE_BUILD_BENCHMARK "Build the Pareto benchmark" ON)

add_library(moe_lookahead INTERFACE)
target_include_directories(moe_lookahead INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(moe_lookahead INTERFACE cxx_std_20)

if(MSVC)
  target_compile_options(moe_lookahead INTERFACE /W4 /permissive-)
  if(MOE_ENABLE_AVX2)
    target_compile_options(moe_lookahead INTERFACE /arch:AVX2)
  endif()
else()
  target_compile_options(moe_lookahead INTERFACE -Wall -Wextra -Wpedantic)
  if(MOE_ENABLE_AVX2)
    target_compile_options(moe_lookahead INTERFACE -mavx2)
  endif()
endif()

if(MOE_BUILD_TESTS)
  enable_testing()
  add_executable(test_lookahead_markov tests/test_lookahead_markov.cpp)
  target_link_libraries(test_lookahead_markov PRIVATE moe_lookahead)
  set(test_names
    trace_round_trip
    corrupt_header_rejection
    low_rank_projection_parity
    multi_hop_accuracy
    rank_aware_cold_tail_recall
    online_regime_shift
    zero_allocation_hot_path
    predictor_bounds_and_reuse)
  foreach(test_name IN LISTS test_names)
    add_test(NAME ${test_name} COMMAND test_lookahead_markov ${test_name})
  endforeach()
endif()

if(MOE_BUILD_BENCHMARK)
  add_executable(bench_lookahead_markov bench/bench_lookahead_markov.cpp)
  target_link_libraries(bench_lookahead_markov PRIVATE moe_lookahead)
endif()
