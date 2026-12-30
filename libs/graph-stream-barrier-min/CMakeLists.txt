cmake_minimum_required(VERSION 3.20)

project(graph_stream_barrier_min VERSION 1.0.0 LANGUAGES CXX)

option(GSBM_BUILD_TESTS "Build the focused correctness tests" ON)
option(GSBM_BUILD_BENCHMARK "Build the deterministic benchmark" ON)
option(GSBM_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(graph_stream_barrier_min STATIC
  src/graph.cpp
  src/barrier_minimizer.cpp
)
target_compile_features(graph_stream_barrier_min PUBLIC cxx_std_20)
target_include_directories(graph_stream_barrier_min
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(graph_stream_barrier_min PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
  target_compile_definitions(graph_stream_barrier_min PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(graph_stream_barrier_min PRIVATE /W4 /permissive-)
else()
  target_compile_options(graph_stream_barrier_min PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

if(GSBM_ENABLE_SANITIZERS AND NOT MSVC)
  target_compile_options(graph_stream_barrier_min PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(graph_stream_barrier_min PUBLIC -fsanitize=address,undefined)
endif()

if(GSBM_BUILD_TESTS)
  enable_testing()
  set(GSBM_TEST_SOURCES
    test_graph_validation
    test_transitive_reduction
    test_stream_assignment
    test_deterministic_parity
    test_empty_and_boundary
    test_allocation_free
    test_reachability
    test_weight_balance
  )
  foreach(test_name IN LISTS GSBM_TEST_SOURCES)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE graph_stream_barrier_min)
    if(MSVC)
      target_compile_options(${test_name} PRIVATE /W4 /permissive-)
    else()
      target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
endif()

if(GSBM_BUILD_BENCHMARK)
  add_executable(graph_stream_barrier_min_bench bench/parallel_dag.cpp)
  target_link_libraries(graph_stream_barrier_min_bench PRIVATE graph_stream_barrier_min)
  if(MSVC)
    target_compile_options(graph_stream_barrier_min_bench PRIVATE /W4 /permissive-)
  else()
    target_compile_options(graph_stream_barrier_min_bench PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  endif()
endif()
