cmake_minimum_required(VERSION 3.21)
project(consistent-hash-ring VERSION 1.0.0 LANGUAGES CXX)

add_library(consistent_hash_ring STATIC src/consistent_hash_ring.cpp)
add_library(consistent_hash_ring::consistent_hash_ring ALIAS consistent_hash_ring)
target_include_directories(consistent_hash_ring PUBLIC include)
target_compile_features(consistent_hash_ring PUBLIC cxx_std_20)
set_target_properties(consistent_hash_ring PROPERTIES CXX_EXTENSIONS OFF)

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(hash_ring_tests tests/hash_ring_tests.cpp)
        target_link_libraries(hash_ring_tests PRIVATE consistent_hash_ring)
        foreach(test IN ITEMS identity ring_disruption weights top_k bounded zipf
                              maglev_balance maglev_disruption edges)
            add_test(NAME ${test} COMMAND hash_ring_tests ${test})
        endforeach()
    endif()

    add_executable(bench_hash_ring bench/bench_hash_ring.cpp)
    target_link_libraries(bench_hash_ring PRIVATE consistent_hash_ring)
endif()
