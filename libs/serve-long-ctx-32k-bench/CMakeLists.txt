cmake_minimum_required(VERSION 3.20)
project(serve-long-ctx-32k-bench VERSION 1.0.0 LANGUAGES CXX)

option(LONGCTX_SANITIZE "Instrument the library and drivers with ASan and UBSan" OFF)
option(LONGCTX_BENCH "Build the long-context benchmark" ON)

find_package(Threads REQUIRED)
add_library(longctx
  src/scoring.cpp
  src/avx2.cpp
  src/index.cpp
  src/arena.cpp
  src/attention.cpp)
add_library(longctx::longctx ALIAS longctx)
target_include_directories(longctx PUBLIC include)
target_compile_features(longctx PUBLIC cxx_std_20)
target_link_libraries(longctx PUBLIC Threads::Threads)
set_target_properties(longctx PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
  target_compile_options(longctx PRIVATE /W4 /permissive- /fp:strict)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86|x86|i.86)$"
     AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "^ARM")
    set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  endif()
else()
  target_compile_options(longctx PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

if(LONGCTX_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "The combined sanitizer build requires GCC or Clang on Linux")
  endif()
  target_compile_options(longctx PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer
                        -fno-sanitize-recover=all)
  target_link_options(longctx PUBLIC -fsanitize=address,undefined)
endif()

include(CTest)
if(BUILD_TESTING)
  foreach(name IN ITEMS index ranking parity arena cycles concurrency attention allocations)
    add_executable(test_${name} tests/test_${name}.cpp)
    target_link_libraries(test_${name} PRIVATE longctx)
    add_test(NAME ${name} COMMAND test_${name})
  endforeach()
endif()

if(LONGCTX_BENCH)
  add_executable(long_ctx_bench bench/long_ctx_bench.cpp)
  target_link_libraries(long_ctx_bench PRIVATE longctx)
endif()
