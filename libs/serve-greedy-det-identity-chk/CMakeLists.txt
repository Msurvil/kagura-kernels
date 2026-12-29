cmake_minimum_required(VERSION 3.20)
project(serve_greedy_det_identity_chk LANGUAGES CXX)

option(IDENTITY_CHK_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(identity_chk
  src/http_sse.cpp
  src/mock_engine.cpp
  src/identity_checker.cpp
)
target_include_directories(identity_chk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(identity_chk PUBLIC cxx_std_20)
if(MSVC)
  target_compile_definitions(identity_chk PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(identity_chk PRIVATE /W4 /permissive-)
else()
  target_compile_options(identity_chk PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(IDENTITY_CHK_ENABLE_SANITIZERS AND NOT MSVC)
  target_compile_options(identity_chk PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(identity_chk PUBLIC -fsanitize=address,undefined)
endif()

add_executable(identity_chk_tests tests/test_suite.cpp)
target_link_libraries(identity_chk_tests PRIVATE identity_chk)

add_executable(identity_chk_bench bench/identity_chk_bench.cpp)
target_link_libraries(identity_chk_bench PRIVATE identity_chk)

add_executable(serve_greedy_det_identity_chk src/main.cpp)
target_link_libraries(serve_greedy_det_identity_chk PRIVATE identity_chk)

enable_testing()
set(IDENTITY_TEST_CASES
  sse_basic
  sse_malformed
  http_response
  engine_parity
  engine_faults
  identity_gates
  identity_fault_diagnostics
  snapshot_roundtrip
  hot_path_capacity
)
foreach(test_case IN LISTS IDENTITY_TEST_CASES)
  add_test(NAME ${test_case} COMMAND identity_chk_tests ${test_case})
endforeach()
