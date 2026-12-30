cmake_minimum_required(VERSION 3.20)
project(data-traj-quality-packer LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
option(TRAJ_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
option(TRAJ_BUILD_BENCHMARK "Build the synthetic streaming benchmark" ON)
include(CTest)

if(MSVC)
    add_compile_options(/W4 /permissive- /Zc:__cplusplus)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(TRAJ_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "The combined sanitizer build requires GCC or Clang on Unix")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(traj_packer STATIC
    src/quality.cpp
    src/packing.cpp
    src/pipeline.cpp
    src/audit.cpp
)
add_library(traj_packer::traj_packer ALIAS traj_packer)
target_include_directories(traj_packer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(traj_packer PUBLIC cxx_std_20)

if(BUILD_TESTING)
    foreach(name IN ITEMS quality structure ffd masks stream boundaries audit allocations utilization)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE traj_packer)
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
endif()

if(TRAJ_BUILD_BENCHMARK)
    add_executable(traj_packer_bench bench/traj_packer_bench.cpp)
    target_link_libraries(traj_packer_bench PRIVATE traj_packer)
endif()
