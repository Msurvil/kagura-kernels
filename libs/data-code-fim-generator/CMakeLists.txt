cmake_minimum_required(VERSION 3.16)
project(data-code-fim-generator LANGUAGES CXX)

option(FIM_SANITIZE "Instrument the library and executables with ASan and UBSan" OFF)
option(FIM_BUILD_BENCH "Build the throughput benchmark" ON)

if(MSVC)
  add_compile_options(/utf-8)
endif()

set(CMAKE_CXX_EXTENSIONS OFF)
add_library(data-code-fim-generator
  src/boundaries.cpp
  src/scanner.cpp
  src/generator.cpp
  src/output.cpp)
add_library(fim::generator ALIAS data-code-fim-generator)
target_include_directories(data-code-fim-generator PUBLIC include)
target_compile_features(data-code-fim-generator PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(data-code-fim-generator PRIVATE /W4 /permissive-)
else()
  target_compile_options(data-code-fim-generator PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

if(FIM_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "FIM_SANITIZE requires a compiler with both ASan and UBSan")
  endif()
  target_compile_options(data-code-fim-generator PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(data-code-fim-generator PUBLIC -fsanitize=address,undefined)
endif()

include(CTest)
if(BUILD_TESTING)
  foreach(suite IN ITEMS utf8 braces python chunks sampling repository output allocations invariants)
    add_executable(test_${suite} tests/test_${suite}.cpp)
    target_link_libraries(test_${suite} PRIVATE fim::generator)
    add_test(NAME ${suite} COMMAND test_${suite})
  endforeach()
endif()

if(FIM_BUILD_BENCH)
  add_executable(fim_gen_bench bench/fim_gen_bench.cpp)
  target_link_libraries(fim_gen_bench PRIVATE fim::generator)
endif()
