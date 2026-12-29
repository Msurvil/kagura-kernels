cmake_minimum_required(VERSION 3.20)
project(ddr5-pcie-bandwidth-arbiter VERSION 0.1.0 LANGUAGES CXX)

option(DDR5_PCIE_BUILD_TESTS "Build tests" ON)
option(DDR5_PCIE_BUILD_BENCH "Build benchmark" ON)

add_library(ddr5_pcie_bandwidth_arbiter src/arbiter.cpp)
target_compile_features(ddr5_pcie_bandwidth_arbiter PUBLIC cxx_std_20)
target_include_directories(ddr5_pcie_bandwidth_arbiter PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
if(MSVC)
  target_compile_options(ddr5_pcie_bandwidth_arbiter PRIVATE /W4 /permissive-)
  target_compile_definitions(ddr5_pcie_bandwidth_arbiter PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  target_compile_options(ddr5_pcie_bandwidth_arbiter PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(DDR5_PCIE_BUILD_TESTS)
  enable_testing()
  add_executable(ddr5_pcie_tests tests/test_arbiter.cpp)
  target_link_libraries(ddr5_pcie_tests PRIVATE ddr5_pcie_bandwidth_arbiter)
  target_compile_features(ddr5_pcie_tests PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ddr5_pcie_tests PRIVATE /W4 /permissive-)
  else()
    target_compile_options(ddr5_pcie_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  foreach(test_name IN ITEMS basic_determinism edge_zero_work budget_bounds adaptive_bandwidth simulator_events pareto_sweep latency zero_alloc reset_behavior nan_inputs explicit_overrides)
    add_test(NAME ${test_name} COMMAND ddr5_pcie_tests ${test_name})
  endforeach()
endif()

if(DDR5_PCIE_BUILD_BENCH)
  add_executable(ddr5_pcie_bench bench/bench_arbiter.cpp)
  target_link_libraries(ddr5_pcie_bench PRIVATE ddr5_pcie_bandwidth_arbiter)
  target_compile_features(ddr5_pcie_bench PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ddr5_pcie_bench PRIVATE /W4 /permissive-)
  else()
    target_compile_options(ddr5_pcie_bench PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

include(GNUInstallDirs)
install(TARGETS ddr5_pcie_bandwidth_arbiter EXPORT ddr5_pcie_bandwidth_arbiterTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT ddr5_pcie_bandwidth_arbiterTargets
  FILE ddr5_pcie_bandwidth_arbiterTargets.cmake
  NAMESPACE ddr5_pcie::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ddr5_pcie_bandwidth_arbiter)
