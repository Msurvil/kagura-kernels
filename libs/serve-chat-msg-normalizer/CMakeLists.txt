cmake_minimum_required(VERSION 3.20)
project(serve-chat-msg-normalizer LANGUAGES CXX)

add_library(serve-chat-msg-normalizer STATIC
    src/normalizer.cpp
    src/render.cpp
    src/budget.cpp)
add_library(chat_norm::chat_norm ALIAS serve-chat-msg-normalizer)
target_include_directories(serve-chat-msg-normalizer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(serve-chat-msg-normalizer PUBLIC cxx_std_20)
set_target_properties(serve-chat-msg-normalizer PROPERTIES CXX_EXTENSIONS OFF)

option(CHAT_NORM_SANITIZE "Instrument with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(CHAT_NORM_BUILD_BENCHMARK "Build the throughput benchmark" OFF)

if(CHAT_NORM_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "CHAT_NORM_SANITIZE requires GCC or Clang with ASan and UBSan")
    endif()
    target_compile_options(serve-chat-msg-normalizer PUBLIC
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(serve-chat-msg-normalizer PUBLIC -fsanitize=address,undefined)
endif()

function(chat_norm_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
endfunction()
chat_norm_warnings(serve-chat-msg-normalizer)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        foreach(suite normalize tools vision render budget summary randomized allocations boundaries)
            add_executable(test_${suite} tests/test_${suite}.cpp)
            target_link_libraries(test_${suite} PRIVATE chat_norm::chat_norm)
            chat_norm_warnings(test_${suite})
            add_test(NAME ${suite} COMMAND test_${suite})
        endforeach()
    endif()
endif()

if(CHAT_NORM_BUILD_BENCHMARK)
    add_executable(chat_norm_bench bench/chat_norm_bench.cpp)
    target_link_libraries(chat_norm_bench PRIVATE chat_norm::chat_norm)
    chat_norm_warnings(chat_norm_bench)
endif()
