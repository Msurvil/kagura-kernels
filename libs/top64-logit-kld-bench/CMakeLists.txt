cmake_minimum_required(VERSION 3.20)
project(top64_logit_kld_bench VERSION 1.0.0 LANGUAGES CXX)

option(TOP64_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TOP64_BUILD_BENCHMARK "Build bench_top64_kld" ON)

include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#if !defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86)
#error Not an x86 target
#endif
int main() { return 0; }" TOP64_X86)

function(top64_settings target)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                                             -Wshadow -ffp-contract=off)
  endif()
  if(TOP64_SANITIZE)
    if(MSVC)
      message(FATAL_ERROR "The combined ASan + UBSan build requires GCC or Clang")
    endif()
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                           -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()

add_library(top64 STATIC src/archive.cpp src/evaluator.cpp src/kernels.cpp src/suite.cpp)
add_library(top64::top64 ALIAS top64)
target_include_directories(top64 PUBLIC include)
target_compile_features(top64 PUBLIC cxx_std_20)
top64_settings(top64)

# Keep the dispatcher and scalar fallback at the target's baseline ISA.
if(TOP64_X86)
  target_sources(top64 PRIVATE src/avx2.cpp)
  target_compile_definitions(top64 PRIVATE TOP64_X86=1)
  if(MSVC)
    set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

if(TOP64_BUILD_BENCHMARK)
  add_executable(bench_top64_kld bench/bench.cpp)
  target_link_libraries(bench_top64_kld PRIVATE top64)
  top64_settings(bench_top64_kld)
endif()

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(CTest)
endif()
if(BUILD_TESTING)
  add_executable(top64_tests tests/tests.cpp)
  target_link_libraries(top64_tests PRIVATE top64)
  top64_settings(top64_tests)
  foreach(test IN ITEMS archive corruption ordering input_errors bounds extreme_rows metrics parity suite)
    add_test(NAME ${test} COMMAND top64_tests ${test})
  endforeach()
  # Global replacement allocation functions belong only in this process.
  add_executable(top64_allocations tests/allocations.cpp)
  target_link_libraries(top64_allocations PRIVATE top64)
  top64_settings(top64_allocations)
  add_test(NAME allocations COMMAND top64_allocations)
endif()
