cmake_minimum_required(VERSION 3.20)
project(hobbit_trace_tier_sim LANGUAGES CXX)

option(HOBBIT_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(hobbit_sim STATIC src/hobbit_sim.cpp)
target_include_directories(hobbit_sim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(hobbit_sim PUBLIC cxx_std_20)
if(MSVC)
  target_compile_options(hobbit_sim PRIVATE /W4)
else()
  target_compile_options(hobbit_sim PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(HOBBIT_ENABLE_SANITIZERS)
  target_compile_options(hobbit_sim PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(hobbit_sim PUBLIC -fsanitize=address,undefined)
endif()

add_executable(hobbit-trace-tier-sim src/main.cpp)
target_link_libraries(hobbit-trace-tier-sim PRIVATE hobbit_sim)
add_executable(bench_hobbit_sim bench/bench_hobbit_sim.cpp)
target_link_libraries(bench_hobbit_sim PRIVATE hobbit_sim)

include(CTest)
enable_testing()
add_executable(hobbit_tests tests/test_hobbit.cpp)
target_link_libraries(hobbit_tests PRIVATE hobbit_sim)
if(HOBBIT_ENABLE_SANITIZERS)
  target_compile_options(hobbit_tests PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(hobbit_tests PRIVATE -fsanitize=address,undefined)
endif()

set(HOBBIT_TEST_NAMES
  budget_invariant
  infeasible_budget
  distinct_policies
  tier_conservation
  zero_allocation_replay
  non_uniform_optimizer
  chronological_trace
  arc_ghost_adaptation)
foreach(test_name IN LISTS HOBBIT_TEST_NAMES)
  add_test(NAME ${test_name} COMMAND hobbit_tests ${test_name})
endforeach()
