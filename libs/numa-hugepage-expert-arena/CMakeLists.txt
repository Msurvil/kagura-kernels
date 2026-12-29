cmake_minimum_required(VERSION 3.20)
project(numa_hugepage_expert_arena VERSION 0.1.0 LANGUAGES CXX)

option(NUMAARENA_BUILD_TESTS "Build unit tests" ON)
option(NUMAARENA_BUILD_BENCHMARK "Build the TLB benchmark" ON)

add_library(numa_hugepage_arena STATIC src/numa_hugepage_arena.cpp)
target_include_directories(numa_hugepage_arena PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(numa_hugepage_arena PUBLIC cxx_std_20)
set_target_properties(numa_hugepage_arena PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(numa_hugepage_arena PRIVATE /W4 /permissive-)
else()
  target_compile_options(numa_hugepage_arena PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(WIN32)
  target_link_libraries(numa_hugepage_arena PRIVATE advapi32)
endif()

if(NUMAARENA_BUILD_TESTS)
  include(CTest)
  enable_testing()
  add_executable(numa_hugepage_arena_tests tests/test_arena.cpp)
  target_link_libraries(numa_hugepage_arena_tests PRIVATE numa_hugepage_arena)
  target_compile_features(numa_hugepage_arena_tests PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(numa_hugepage_arena_tests PRIVATE /W4 /permissive-)
  else()
    target_compile_options(numa_hugepage_arena_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()

  set(NUMAARENA_TEST_CASES
      lifecycle
      ceiling
      mode_reporting
      alignment
      prefault
      slot_reuse
      bounds
      concurrent_slots
      numa_request
      fixed_slots)
  foreach(test_case IN LISTS NUMAARENA_TEST_CASES)
    add_test(NAME arena_${test_case} COMMAND numa_hugepage_arena_tests ${test_case})
  endforeach()
endif()

if(NUMAARENA_BUILD_BENCHMARK)
  add_executable(bench_hugepage_arena benchmark/bench_hugepage_arena.cpp)
  target_link_libraries(bench_hugepage_arena PRIVATE numa_hugepage_arena)
  target_compile_features(bench_hugepage_arena PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(bench_hugepage_arena PRIVATE /W4 /permissive-)
  else()
    target_compile_options(bench_hugepage_arena PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

include(GNUInstallDirs)
install(TARGETS numa_hugepage_arena ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
