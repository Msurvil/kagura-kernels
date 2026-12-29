cmake_minimum_required(VERSION 3.20)

project(sm86_mxfp4_iq2xxs_dual_moe_cta VERSION 1.0.0 LANGUAGES CXX)

include(CheckLanguage)
check_language(CUDA)
option(ENABLE_CUDA "Build the sm_86 CUDA kernel when nvcc is available" ON)

set(SM86_MOE_SOURCES src/sm86_moe.cpp)
if(ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures" FORCE)
    list(APPEND SM86_MOE_SOURCES src/cuda_kernel.cu)
else()
    list(APPEND SM86_MOE_SOURCES src/cuda_unavailable.cpp)
endif()

add_library(sm86_mxfp4_iq2xxs_dual_moe_cta ${SM86_MOE_SOURCES})
add_library(sm86_moe::cta ALIAS sm86_mxfp4_iq2xxs_dual_moe_cta)
target_include_directories(sm86_mxfp4_iq2xxs_dual_moe_cta
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:include>)
target_compile_features(sm86_mxfp4_iq2xxs_dual_moe_cta PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(sm86_mxfp4_iq2xxs_dual_moe_cta PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    target_compile_options(sm86_mxfp4_iq2xxs_dual_moe_cta PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    set_target_properties(sm86_mxfp4_iq2xxs_dual_moe_cta PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES 86)
    target_compile_options(sm86_mxfp4_iq2xxs_dual_moe_cta PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(sm86_moe_tests tests/test_moe.cpp)
    target_link_libraries(sm86_moe_tests PRIVATE sm86_moe::cta)
    target_compile_features(sm86_moe_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(sm86_moe_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    else()
        target_compile_options(sm86_moe_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    foreach(test_name IN ITEMS
            constants_and_layout
            mxfp4_roundtrip
            iq2xxs_roundtrip
            mixed_batch_reference
            edge_batches
            invalid_inputs
            zero_alloc_hot_path
            status_strings
            default_shape_storage
            cpu_benchmark_smoke)
        add_test(NAME ${test_name} COMMAND sm86_moe_tests ${test_name})
    endforeach()

    add_executable(sm86_moe_bench bench/bench_moe.cpp)
    target_link_libraries(sm86_moe_bench PRIVATE sm86_moe::cta)
    target_compile_features(sm86_moe_bench PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(sm86_moe_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    else()
        target_compile_options(sm86_moe_bench PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(ENABLE_CUDA AND CMAKE_CUDA_COMPILER AND BUILD_TESTING)
    add_executable(sm86_moe_cuda_tests tests/test_cuda.cu)
    target_link_libraries(sm86_moe_cuda_tests PRIVATE sm86_moe::cta)
    set_target_properties(sm86_moe_cuda_tests PROPERTIES CUDA_STANDARD 20 CUDA_ARCHITECTURES 86)
    add_test(NAME cuda_mixed_batch COMMAND sm86_moe_cuda_tests)

    add_executable(sm86_moe_cuda_bench bench/bench_cuda.cu)
    target_link_libraries(sm86_moe_cuda_bench PRIVATE sm86_moe::cta)
    set_target_properties(sm86_moe_cuda_bench PROPERTIES CUDA_STANDARD 20 CUDA_ARCHITECTURES 86)
    add_test(NAME cuda_benchmark_smoke COMMAND sm86_moe_cuda_bench 1)
endif()

include(GNUInstallDirs)
install(TARGETS sm86_mxfp4_iq2xxs_dual_moe_cta EXPORT sm86_moe_targets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT sm86_moe_targets NAMESPACE sm86_moe:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sm86_moe)
install(FILES LICENSE NOTICE README.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
