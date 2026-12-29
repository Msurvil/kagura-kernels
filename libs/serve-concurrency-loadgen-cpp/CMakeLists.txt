cmake_minimum_required(VERSION 3.20)
project(serve-concurrency-loadgen-cpp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)
option(LOADGEN_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(LOADGEN_WERROR "Treat compiler warnings as errors" OFF)

add_library(loadgen_options INTERFACE)
target_compile_features(loadgen_options INTERFACE cxx_std_20)
if(MSVC)
  target_compile_options(loadgen_options INTERFACE /W4 /permissive- /utf-8
    $<$<BOOL:${LOADGEN_WERROR}>:/WX>)
else()
  target_compile_options(loadgen_options INTERFACE -Wall -Wextra -Wpedantic -Wconversion
    -Wshadow $<$<BOOL:${LOADGEN_WERROR}>:-Werror>)
endif()
if(MINGW)
  # Keep the Windows binaries portable without extra compiler runtime DLLs.
  target_link_options(loadgen_options INTERFACE -static)
endif()
if(LOADGEN_SANITIZE)
  if(MSVC OR WIN32)
    message(FATAL_ERROR "Use GCC or Clang on Linux for ASan + UBSan")
  endif()
  target_compile_options(loadgen_options INTERFACE -fsanitize=address,undefined
    -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(loadgen_options INTERFACE -fsanitize=address,undefined)
endif()

add_library(loadgen_core
  src/json.cpp src/protocol.cpp src/net.cpp src/client.cpp src/mock.cpp src/report.cpp)
target_include_directories(loadgen_core PUBLIC include PRIVATE src)
target_link_libraries(loadgen_core PUBLIC loadgen_options Threads::Threads)
if(WIN32)
  target_compile_definitions(loadgen_core PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0601)
  target_link_libraries(loadgen_core PUBLIC ws2_32)
endif()

add_executable(loadgen src/main.cpp)
target_link_libraries(loadgen PRIVATE loadgen_core)
add_executable(bench_loadgen src/bench.cpp)
target_link_libraries(bench_loadgen PRIVATE loadgen_core)

include(CTest)
if(BUILD_TESTING)
  add_executable(loadgen_tests tests/tests.cpp)
  target_include_directories(loadgen_tests PRIVATE src)
  target_link_libraries(loadgen_tests PRIVATE loadgen_core)
  foreach(test json chunked content_length invalid_http sse invalid_sse metrics solo parity
               divergence disconnect burst simultaneous report deadline validation)
    add_test(NAME ${test} COMMAND loadgen_tests ${test})
    set_tests_properties(${test} PROPERTIES TIMEOUT 20)
  endforeach()
  add_test(NAME cli COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:loadgen>
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.cmake)
  set_tests_properties(cli PROPERTIES TIMEOUT 20)
endif()
