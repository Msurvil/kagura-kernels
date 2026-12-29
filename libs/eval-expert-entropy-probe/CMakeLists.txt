cmake_minimum_required(VERSION 3.16)
project(eval-expert-entropy-probe VERSION 1.0.0 LANGUAGES CXX)

option(ENTROPY_PROBE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ENTROPY_PROBE_BENCHMARK "Build the routing benchmark" ON)

if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(ENTROPY_PROBE_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "The combined sanitizer build requires GCC or Clang with Unix flags")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(entropy_probe
    src/routing.cpp
    src/analysis.cpp
    src/dashboard.cpp
)
add_library(entropy_probe::entropy_probe ALIAS entropy_probe)
target_include_directories(entropy_probe PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(entropy_probe PUBLIC cxx_std_20)
set_target_properties(entropy_probe PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(entropy_probe PRIVATE /W4 /permissive-)
else()
    target_compile_options(entropy_probe PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        foreach(suite IN ITEMS identities zipf routing alerts comparison boundaries parity allocations dashboard)
            add_executable(test_${suite} tests/test_${suite}.cpp)
            target_link_libraries(test_${suite} PRIVATE entropy_probe)
            add_test(NAME ${suite} COMMAND test_${suite})
        endforeach()
    endif()
    if(ENTROPY_PROBE_BENCHMARK)
        add_executable(entropy_probe_bench bench/entropy_probe_bench.cpp)
        target_link_libraries(entropy_probe_bench PRIVATE entropy_probe)
    endif()
endif()
