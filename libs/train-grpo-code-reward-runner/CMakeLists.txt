cmake_minimum_required(VERSION 3.20)
project(train-grpo-code-reward-runner VERSION 1.0.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    include(CTest)
    set(GRPO_STANDALONE ON)
else()
    set(GRPO_STANDALONE OFF)
endif()
option(GRPO_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(GRPO_BENCHMARK "Build the reward throughput benchmark" ${GRPO_STANDALONE})

set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

if(GRPO_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
        message(FATAL_ERROR "GRPO_SANITIZERS requires GCC or Clang on Linux")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(grpo_reward STATIC
    src/reward.cpp
    src/advantage.cpp
    src/process.cpp
)
if(WIN32)
    target_sources(grpo_reward PRIVATE src/process_windows.cpp)
else()
    target_sources(grpo_reward PRIVATE src/process_posix.cpp)
endif()
add_library(grpo::reward ALIAS grpo_reward)
target_include_directories(grpo_reward PUBLIC include)
target_compile_features(grpo_reward PUBLIC cxx_std_20)
target_link_libraries(grpo_reward PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(grpo_reward PRIVATE /W4 /permissive- /fp:precise)
else()
    target_compile_options(grpo_reward PRIVATE -Wall -Wextra -Wpedantic -Wconversion -ffp-contract=off)
endif()

if(GRPO_STANDALONE AND BUILD_TESTING)
    add_subdirectory(tests)
endif()

if(GRPO_BENCHMARK)
    add_executable(grpo_reward_bench bench/grpo_reward_bench.cpp)
    target_link_libraries(grpo_reward_bench PRIVATE grpo::reward)
endif()
