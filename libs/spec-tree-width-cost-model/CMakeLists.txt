cmake_minimum_required(VERSION 3.20)
project(report_engine VERSION 0.1.0 LANGUAGES CXX)

option(REPORT_ENGINE_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(report_engine STATIC
  src/tree_cost_model.cpp
)
target_include_directories(report_engine PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(report_engine PUBLIC cxx_std_20)
if(MSVC)
  target_compile_definitions(report_engine PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(report_engine PRIVATE /W4)
else()
  target_compile_options(report_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(REPORT_ENGINE_ENABLE_SANITIZERS AND NOT MSVC)
  target_compile_options(report_engine PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(report_engine PUBLIC -fsanitize=address,undefined)
endif()

include(CTest)
if(BUILD_TESTING)
  function(add_report_engine_test test_name source_file)
    add_executable(${test_name} ${source_file})
    target_link_libraries(${test_name} PRIVATE report_engine)
    add_test(NAME ${test_name} COMMAND ${test_name})
  endfunction()

  add_report_engine_test(test_topology_expectation tests/test_topology_expectation.cpp)
  add_report_engine_test(test_probability_conservation tests/test_probability_conservation.cpp)
  add_report_engine_test(test_monte_carlo_parity tests/test_monte_carlo_parity.cpp)
  add_report_engine_test(test_cost_model tests/test_cost_model.cpp)
  add_report_engine_test(test_optimizer tests/test_optimizer.cpp)
  add_report_engine_test(test_boundaries tests/test_boundaries.cpp)
  add_report_engine_test(test_no_alloc_hot_path tests/test_no_alloc_hot_path.cpp)
endif()

add_executable(tree_cost_bench bench/tree_cost_bench.cpp)
target_link_libraries(tree_cost_bench PRIVATE report_engine)
