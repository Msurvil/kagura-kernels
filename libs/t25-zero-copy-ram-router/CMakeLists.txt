cmake_minimum_required(VERSION 3.20)
project(t25_zero_copy_ram_router VERSION 0.1.0 LANGUAGES CXX)

option(T25_BUILD_TESTS "Build the router tests" ON)
option(T25_BUILD_BENCHMARK "Build the microbenchmark" ON)

add_library(t25_router INTERFACE)
add_library(t25-zero-copy-ram-router ALIAS t25_router)
target_include_directories(t25_router INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(t25_router INTERFACE cxx_std_20)
if(MSVC)
  target_compile_options(t25_router INTERFACE /W4)
else()
  target_compile_options(t25_router INTERFACE -Wall -Wextra -Wpedantic)
endif()

if(T25_BUILD_TESTS)
  enable_testing()
  add_executable(t25_router_tests tests/router_tests.cpp)
  target_link_libraries(t25_router_tests PRIVATE t25_router)
  if(NOT MSVC)
    target_link_libraries(t25_router_tests PRIVATE pthread)
  endif()
  foreach(test_name IN ITEMS
      pointer_identity
      lease_eviction_barrier
      all_slots_pinned
      generation_aba
      hot_lookup
      contention_stress
      invariant_audit
      external_arenas)
    add_test(NAME ${test_name} COMMAND t25_router_tests ${test_name})
  endforeach()
endif()

if(T25_BUILD_BENCHMARK)
  add_executable(bench_t25_router bench/bench_t25_router.cpp)
  target_link_libraries(bench_t25_router PRIVATE t25_router)
  if(NOT MSVC)
    target_link_libraries(bench_t25_router PRIVATE pthread)
  endif()
endif()

include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE README.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
