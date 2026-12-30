cmake_minimum_required(VERSION 3.20)
project(graph_plan_bytecode_vm VERSION 1.0.0 LANGUAGES CXX)

option(GPVM_BUILD_TESTS "Build the focused correctness tests" ON)
option(GPVM_BUILD_BENCHMARKS "Build the dispatch benchmark" ON)

add_library(graph_plan_bytecode_vm STATIC src/bytecode_vm.cpp)
target_compile_features(graph_plan_bytecode_vm PUBLIC cxx_std_20)
target_include_directories(graph_plan_bytecode_vm
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(graph_plan_bytecode_vm PROPERTIES
    CXX_EXTENSIONS OFF
    OUTPUT_NAME graph_plan_bytecode_vm)

if (MSVC)
    target_compile_definitions(graph_plan_bytecode_vm PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(graph_plan_bytecode_vm PRIVATE /W4 /permissive-)
else()
    target_compile_options(graph_plan_bytecode_vm PRIVATE -Wall -Wextra -Wpedantic)
endif()

if (GPVM_BUILD_TESTS)
    enable_testing()
    set(GPVM_TESTS
        compile_execute
        validation
        edge_cases
        deterministic
        zero_alloc
        memory_bounds
        parity
        boundary)
    foreach(test_name IN LISTS GPVM_TESTS)
        add_executable(test_${test_name} tests/test_${test_name}.cpp)
        target_link_libraries(test_${test_name} PRIVATE graph_plan_bytecode_vm)
        target_compile_features(test_${test_name} PRIVATE cxx_std_20)
        if (MSVC)
            target_compile_definitions(test_${test_name} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
            target_compile_options(test_${test_name} PRIVATE /W4 /permissive-)
        else()
            target_compile_options(test_${test_name} PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        add_test(NAME ${test_name} COMMAND test_${test_name})
    endforeach()
endif()

if (GPVM_BUILD_BENCHMARKS)
    add_executable(graph_plan_bytecode_vm_bench bench/bench_dispatch.cpp)
    target_link_libraries(graph_plan_bytecode_vm_bench PRIVATE graph_plan_bytecode_vm)
    target_compile_features(graph_plan_bytecode_vm_bench PRIVATE cxx_std_20)
    if (MSVC)
        target_compile_definitions(graph_plan_bytecode_vm_bench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_compile_options(graph_plan_bytecode_vm_bench PRIVATE /W4 /permissive-)
    else()
        target_compile_options(graph_plan_bytecode_vm_bench PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

include(GNUInstallDirs)
install(TARGETS graph_plan_bytecode_vm
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
