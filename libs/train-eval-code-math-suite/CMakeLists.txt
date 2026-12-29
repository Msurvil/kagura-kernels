cmake_minimum_required(VERSION 3.20)
project(train_eval_code_math_suite LANGUAGES CXX)

option(TECM_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(tecm
  src/metrics.cpp
  src/math_grader.cpp
  src/format_grader.cpp
  src/code_grader.cpp
  src/runner.cpp
)
target_include_directories(tecm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(MSVC)
  target_compile_definitions(tecm PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(tecm PRIVATE /W4 /permissive-)
else()
  target_compile_options(tecm PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(TECM_ENABLE_SANITIZERS AND NOT MSVC)
  target_compile_options(tecm PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(tecm PUBLIC -fsanitize=address,undefined)
endif()

include(CTest)
enable_testing()
function(add_tecm_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE tecm)
  add_test(NAME ${name} COMMAND ${name})
endfunction()
add_tecm_test(test_metrics tests/test_metrics.cpp)
add_tecm_test(test_math tests/test_math.cpp)
add_tecm_test(test_format tests/test_format.cpp)
add_tecm_test(test_code tests/test_code.cpp)
add_tecm_test(test_runner tests/test_runner.cpp)
add_tecm_test(test_determinism tests/test_determinism.cpp)

add_executable(eval_suite_bench bench/eval_suite_bench.cpp)
target_link_libraries(eval_suite_bench PRIVATE tecm)
