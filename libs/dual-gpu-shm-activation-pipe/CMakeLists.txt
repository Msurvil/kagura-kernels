cmake_minimum_required(VERSION 3.20)
project(dual-gpu-shm-activation-pipe VERSION 0.1.0 LANGUAGES CXX)

find_package(Threads REQUIRED)

option(DGSHM_BUILD_TESTS "Build tests" ON)
option(DGSHM_BUILD_BENCHMARK "Build benchmark" ON)

add_library(dual_gpu_shm_activation_pipe STATIC
    src/activation_pipe.cpp
)
target_include_directories(dual_gpu_shm_activation_pipe PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(dual_gpu_shm_activation_pipe PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(dual_gpu_shm_activation_pipe PRIVATE /W4)
else()
    target_compile_options(dual_gpu_shm_activation_pipe PRIVATE -Wall -Wextra -Wpedantic)
endif()
target_link_libraries(dual_gpu_shm_activation_pipe PUBLIC Threads::Threads)

if(DGSHM_BUILD_TESTS)
    enable_testing()
    add_executable(test_shm_pipe tests/test_shm_pipe.cpp)
    target_link_libraries(test_shm_pipe PRIVATE dual_gpu_shm_activation_pipe)
    target_compile_features(test_shm_pipe PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(test_shm_pipe PRIVATE /W4)
    else()
        target_compile_options(test_shm_pipe PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    set(DGSHM_TESTS
        abi_layout
        roundtrip_m1
        roundtrip_m4
        roundtrip_m5
        roundtrip_m8
        checksum_stress
        corrupt_header
        timeout_and_shutdown
        peer_death
    )
    foreach(test_name IN LISTS DGSHM_TESTS)
        add_test(NAME ${test_name} COMMAND test_shm_pipe ${test_name})
    endforeach()
    set_tests_properties(${DGSHM_TESTS} PROPERTIES TIMEOUT 5)
endif()

if(DGSHM_BUILD_BENCHMARK)
    add_executable(bench_shm_pipe bench/bench_shm_pipe.cpp)
    target_link_libraries(bench_shm_pipe PRIVATE dual_gpu_shm_activation_pipe)
    target_compile_features(bench_shm_pipe PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(bench_shm_pipe PRIVATE /W4)
    else()
        target_compile_options(bench_shm_pipe PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

include(GNUInstallDirs)
install(TARGETS dual_gpu_shm_activation_pipe EXPORT dual_gpu_shm_activation_pipe_targets)
install(FILES include/dual_gpu_shm_activation_pipe.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT dual_gpu_shm_activation_pipe_targets
    FILE dual_gpu_shm_activation_pipe-config.cmake
    NAMESPACE dual_gpu_shm::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dual_gpu_shm_activation_pipe)
