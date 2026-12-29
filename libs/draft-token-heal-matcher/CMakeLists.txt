cmake_minimum_required(VERSION 3.16)
project(draft_token_heal_matcher VERSION 1.0.0 LANGUAGES CXX)

add_library(draft_token_heal_matcher STATIC
    src/vocabulary.cpp
    src/reconciler.cpp
)
add_library(token_heal::matcher ALIAS draft_token_heal_matcher)
target_include_directories(draft_token_heal_matcher PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(draft_token_heal_matcher PUBLIC cxx_std_20)
set_target_properties(draft_token_heal_matcher PROPERTIES CXX_EXTENSIONS OFF)

option(TOKEN_HEAL_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
if(TOKEN_HEAL_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "TOKEN_HEAL_SANITIZE requires GCC or Clang with ASan and UBSan")
    endif()
    target_compile_options(draft_token_heal_matcher PUBLIC
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(draft_token_heal_matcher PUBLIC -fsanitize=address,undefined)
endif()

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        foreach(suite IN ITEMS vocabulary rewind alignment masks bytes limits parity stress allocations)
            add_executable(test_${suite} tests/test_${suite}.cpp)
            target_link_libraries(test_${suite} PRIVATE token_heal::matcher)
            add_test(NAME ${suite} COMMAND test_${suite})
        endforeach()
    endif()

    option(TOKEN_HEAL_BENCH "Build the token healing benchmark" ON)
    if(TOKEN_HEAL_BENCH)
        add_executable(token_heal_bench bench/token_heal_bench.cpp)
        target_link_libraries(token_heal_bench PRIVATE token_heal::matcher)
    endif()
endif()
