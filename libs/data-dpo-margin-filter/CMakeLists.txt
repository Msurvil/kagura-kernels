cmake_minimum_required(VERSION 3.21)
project(data-dpo-margin-filter VERSION 1.0.0 LANGUAGES CXX)

option(DPO_BUILD_BENCHMARK "Build the synthetic dataset benchmark" ${PROJECT_IS_TOP_LEVEL})
option(DPO_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)

add_library(dpo_filter STATIC
    src/reward.cpp
    src/filter.cpp
    src/curriculum.cpp)
add_library(dpo::filter ALIAS dpo_filter)
target_include_directories(dpo_filter PUBLIC include)
target_compile_features(dpo_filter PUBLIC cxx_std_20)

function(dpo_configure target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    endif()
    if(DPO_SANITIZERS)
        if(MSVC)
            message(FATAL_ERROR "DPO_SANITIZERS requires a toolchain with ASan and UBSan")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
            -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

dpo_configure(dpo_filter)
if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        foreach(test IN ITEMS reward bias margin length split curriculum parity allocations boundaries)
            add_executable(test_${test} tests/test_${test}.cpp)
            target_link_libraries(test_${test} PRIVATE dpo::filter)
            dpo_configure(test_${test})
            add_test(NAME ${test} COMMAND test_${test})
        endforeach()
    endif()
endif()

if(DPO_BUILD_BENCHMARK)
    add_executable(dpo_filter_bench bench/dpo_filter_bench.cpp)
    target_link_libraries(dpo_filter_bench PRIVATE dpo::filter)
    dpo_configure(dpo_filter_bench)
endif()
