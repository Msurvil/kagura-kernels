cmake_minimum_required(VERSION 3.20)
project(sampler-warp-cpu VERSION 1.0.0 LANGUAGES CXX)

option(SAMPLER_WARP_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(SAMPLER_WARP_BENCHMARK "Build bench_sampler" OFF)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(CTest)
endif()

function(sampler_warp_configure target)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /fp:strict)
  else()
    target_compile_options(${target} PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -fno-fast-math -ffp-contract=off)
  endif()
  if(SAMPLER_WARP_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      message(FATAL_ERROR "Sanitizers require a GCC or Clang toolchain with ASan and UBSan")
    endif()
    target_compile_options(${target} PRIVATE
      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(${target} PUBLIC -fsanitize=address,undefined)
  endif()
endfunction()

add_library(sampler-warp-cpu STATIC src/sampler.cpp)
add_library(sampler_warp::cpu ALIAS sampler-warp-cpu)
target_compile_features(sampler-warp-cpu PUBLIC cxx_std_20)
target_include_directories(sampler-warp-cpu PUBLIC include)
sampler_warp_configure(sampler-warp-cpu)

if(BUILD_TESTING AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  add_executable(test_sampler tests/test_sampler.cpp)
  target_link_libraries(test_sampler PRIVATE sampler_warp::cpu)
  sampler_warp_configure(test_sampler)
  foreach(suite IN ITEMS philox greedy temperature penalties dry top_k top_p min_p typical_p
                         xtc masks pipeline allocation categorical)
    add_test(NAME ${suite} COMMAND test_sampler ${suite})
  endforeach()
endif()

if(SAMPLER_WARP_BENCHMARK)
  add_executable(bench_sampler bench/bench_sampler.cpp)
  target_link_libraries(bench_sampler PRIVATE sampler_warp::cpu)
  sampler_warp_configure(bench_sampler)
endif()
