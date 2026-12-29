cmake_minimum_required(VERSION 3.16)
project(train-trace-dedup-minhash-sft LANGUAGES CXX)

option(TRACE_DEDUP_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TRACE_DEDUP_BENCH "Build the synthetic benchmark" ON)

if(TRACE_DEDUP_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        message(FATAL_ERROR "Sanitizers require a GCC or Clang driver on this platform")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

if(MSVC)
    add_compile_options(/W4 /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(trace_dedup STATIC
    src/content.cpp
    src/sha256.cpp
    src/minhash.cpp
    src/dedup.cpp
    src/splitter.cpp)
add_library(trace_dedup::trace_dedup ALIAS trace_dedup)
target_include_directories(trace_dedup PUBLIC include)
target_compile_features(trace_dedup PUBLIC cxx_std_20)
set_target_properties(trace_dedup PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
if(BUILD_TESTING)
    foreach(name content minhash detection splitter recall parity allocations boundaries)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE trace_dedup)
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
endif()

if(TRACE_DEDUP_BENCH)
    add_executable(dedup_minhash_bench bench/dedup_minhash_bench.cpp)
    target_link_libraries(dedup_minhash_bench PRIVATE trace_dedup)
endif()
