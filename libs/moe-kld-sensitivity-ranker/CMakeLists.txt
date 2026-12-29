cmake_minimum_required(VERSION 3.16)
project(moe-kld-sensitivity-ranker VERSION 1.0.0 LANGUAGES CXX)

function(moe_kld_configure target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

add_library(moe_kld_ranker src/ranker.cpp src/exact_dp.cpp)
add_library(moe_kld::ranker ALIAS moe_kld_ranker)
target_include_directories(moe_kld_ranker PUBLIC include)
target_compile_features(moe_kld_ranker PUBLIC cxx_std_20)
moe_kld_configure(moe_kld_ranker)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(test_kld_ranker tests/test_ranker.cpp)
        target_link_libraries(test_kld_ranker PRIVATE moe_kld::ranker)
        moe_kld_configure(test_kld_ranker)
        foreach(case IN ITEMS constraints infeasible dominance_500 brute_force
                zero_sensitivity deterministic greedy_fallback validation
                units_and_overflow pareto_csv flat_routing)
            add_test(NAME ${case} COMMAND test_kld_ranker ${case})
        endforeach()
    endif()

    add_executable(bench_kld_ranker bench/bench_kld_ranker.cpp)
    target_link_libraries(bench_kld_ranker PRIVATE moe_kld::ranker)
    moe_kld_configure(bench_kld_ranker)

    add_executable(sweep_kld_ranker examples/sweep.cpp)
    target_link_libraries(sweep_kld_ranker PRIVATE moe_kld::ranker)
    moe_kld_configure(sweep_kld_ranker)
endif()
