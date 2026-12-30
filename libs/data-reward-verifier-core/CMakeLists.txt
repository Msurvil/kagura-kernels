cmake_minimum_required(VERSION 3.21)
project(data-reward-verifier-core VERSION 1.0.0 LANGUAGES CXX)

option(REWARD_CORE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
option(REWARD_CORE_BENCHMARK "Build the throughput benchmark" ${PROJECT_IS_TOP_LEVEL})
option(REWARD_CORE_TESTS "Build the test suite" ${PROJECT_IS_TOP_LEVEL})

add_library(reward_core STATIC
    src/rational.cpp
    src/math.cpp
    src/reports.cpp
    src/junit.cpp
    src/code.cpp)
add_library(reward_core::reward_core ALIAS reward_core)
target_compile_features(reward_core PUBLIC cxx_std_20)
target_include_directories(reward_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
set_target_properties(reward_core PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(reward_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(reward_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(REWARD_CORE_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "REWARD_CORE_SANITIZERS requires GCC or Clang on Linux")
    endif()
    target_compile_options(reward_core PUBLIC -fsanitize=address,undefined
        -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(reward_core PUBLIC -fsanitize=address,undefined)
endif()

if(REWARD_CORE_TESTS)
    enable_testing()
    foreach(suite IN ITEMS fractions parser algebra guards reports grading parity determinism allocations)
        add_executable(test_${suite} tests/test_${suite}.cpp)
        target_link_libraries(test_${suite} PRIVATE reward_core)
        add_test(NAME ${suite} COMMAND test_${suite})
    endforeach()
endif()

if(REWARD_CORE_BENCHMARK)
    add_executable(reward_core_bench bench/reward_core_bench.cpp)
    target_link_libraries(reward_core_bench PRIVATE reward_core)
endif()

install(TARGETS reward_core EXPORT reward_coreTargets ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
install(EXPORT reward_coreTargets NAMESPACE reward_core:: DESTINATION lib/cmake/reward_core
        FILE reward_coreConfig.cmake)
