cmake_minimum_required(VERSION 3.21)
project(msgpack-zero-copy VERSION 1.0.0 LANGUAGES CXX)

add_library(msgpack-zero-copy INTERFACE)
add_library(msgpack::msgpack ALIAS msgpack-zero-copy)
target_include_directories(msgpack-zero-copy INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")
target_compile_features(msgpack-zero-copy INTERFACE cxx_std_20)

if(NOT PROJECT_IS_TOP_LEVEL)
    return()
endif()

include(CTest)
option(MSGPACK_BUILD_BENCHMARK "Build the token batch benchmark" ON)
option(MSGPACK_SANITIZERS "Run project executables with ASan and UBSan" OFF)

function(msgpack_executable target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE msgpack::msgpack)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow)
    endif()
    if(MSGPACK_SANITIZERS)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "Combined ASan and UBSan require GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
            -fno-sanitize-recover=all -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

if(BUILD_TESTING)
    msgpack_executable(test_msgpack tests/test_msgpack.cpp)
    msgpack_executable(fuzz_msgpack tests/fuzz_msgpack.cpp)
    add_test(NAME codec COMMAND test_msgpack)
    add_test(NAME mutations COMMAND fuzz_msgpack)
    set_tests_properties(mutations PROPERTIES TIMEOUT 2)
endif()

if(MSGPACK_BUILD_BENCHMARK)
    msgpack_executable(bench_msgpack bench/bench_msgpack.cpp)
endif()
