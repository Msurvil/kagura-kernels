cmake_minimum_required(VERSION 3.20)
project(draft-async-promo-stream-mgr LANGUAGES CXX)

option(DRAFT_PROMO_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(DRAFT_PROMO_BENCH "Build the promotion benchmark" ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

add_library(draft_promo STATIC
    src/manager.cpp
    src/sim_backend.cpp
    src/cpu_backend.cpp)
target_include_directories(draft_promo PUBLIC include)
target_compile_features(draft_promo PUBLIC cxx_std_20)
target_link_libraries(draft_promo PUBLIC Threads::Threads)
if(MSVC)
    target_compile_options(draft_promo PRIVATE /W4 /permissive-)
else()
    target_compile_options(draft_promo PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

if(DRAFT_PROMO_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "The combined ASan/UBSan build requires GCC or Clang")
    endif()
    target_compile_options(draft_promo PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(draft_promo PUBLIC -fsanitize=address,undefined)
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(name IN ITEMS lifecycle policy simulator drain parity cpu_stress allocations boundaries)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE draft_promo)
        add_test(NAME ${name} COMMAND test_${name})
        set_tests_properties(${name} PROPERTIES TIMEOUT 45)
    endforeach()
endif()

if(DRAFT_PROMO_BENCH)
    add_executable(promo_stream_bench bench/promo_stream_bench.cpp)
    target_link_libraries(promo_stream_bench PRIVATE draft_promo)
endif()
