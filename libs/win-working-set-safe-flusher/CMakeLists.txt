cmake_minimum_required(VERSION 3.20)
project(win-working-set-safe-flusher VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
option(WSF_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
option(WSF_BUILD_BENCHMARK "Build the region flusher benchmark" ON)

if(WSF_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "WSF_SANITIZERS needs GCC or Clang with ASan and UBSan")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all
                        -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

if(MSVC)
    add_compile_options(/W4 /permissive- /Zc:__cplusplus)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(wsf STATIC
    src/region_registry.cpp
    src/flusher.cpp
    src/native.cpp
    src/simulator.cpp)
add_library(wsf::wsf ALIAS wsf)
target_compile_features(wsf PUBLIC cxx_std_20)
target_include_directories(wsf PUBLIC include)

include(CTest)
if(BUILD_TESTING)
    foreach(test IN ITEMS registry policy protection flusher simulator parity no_alloc native)
        add_executable(test_${test} tests/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE wsf::wsf)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
endif()

if(WSF_BUILD_BENCHMARK)
    add_executable(flusher_bench bench/flusher_bench.cpp)
    target_link_libraries(flusher_bench PRIVATE wsf::wsf)
endif()
