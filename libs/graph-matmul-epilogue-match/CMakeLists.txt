cmake_minimum_required(VERSION 3.20)
project(graph_matmul_epilogue_match VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

option(GME_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(graph_matmul_epilogue_match STATIC
    src/ir.cpp
    src/matcher.cpp
    src/rewriter.cpp
)
add_library(graph_matmul_epilogue_match::graph_matmul_epilogue_match ALIAS graph_matmul_epilogue_match)

target_compile_features(graph_matmul_epilogue_match PUBLIC cxx_std_20)
target_include_directories(graph_matmul_epilogue_match
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_options(graph_matmul_epilogue_match PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)

if(GME_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(graph_matmul_epilogue_match PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(graph_matmul_epilogue_match PUBLIC -fsanitize=address,undefined)
endif()

include(CTest)
if(BUILD_TESTING)
    function(gme_add_test test_name source_name)
        add_executable(${test_name} ${source_name})
        target_link_libraries(${test_name} PRIVATE graph_matmul_epilogue_match)
        target_compile_features(${test_name} PRIVATE cxx_std_20)
        if(GME_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
            target_compile_options(${test_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${test_name} PRIVATE -fsanitize=address,undefined)
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    gme_add_test(test_ir tests/test_ir.cpp)
    gme_add_test(test_matcher tests/test_matcher.cpp)
    gme_add_test(test_invalid_patterns tests/test_invalid_patterns.cpp)
    gme_add_test(test_rewriter tests/test_rewriter.cpp)
    gme_add_test(test_determinism tests/test_determinism.cpp)
    gme_add_test(test_no_alloc tests/test_no_alloc.cpp)
    gme_add_test(test_boundaries tests/test_boundaries.cpp)
endif()

add_executable(gme_match_bench bench/match_bench.cpp)
target_link_libraries(gme_match_bench PRIVATE graph_matmul_epilogue_match)
target_compile_features(gme_match_bench PRIVATE cxx_std_20)
if(GME_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(gme_match_bench PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(gme_match_bench PRIVATE -fsanitize=address,undefined)
endif()
