cmake_minimum_required(VERSION 3.20)
project(draft-conf-depth-controller LANGUAGES CXX)

option(CONF_DEPTH_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(CONF_DEPTH_BUILD_BENCH "Build the trace benchmark" ON)
option(BUILD_TESTING "Build the controller tests" ON)

function(conf_depth_settings target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    if(CONF_DEPTH_SANITIZE)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "The combined sanitizers require GCC or Clang with a Unix driver")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined
            -fno-sanitize-recover=all -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

add_library(draft-conf-depth-controller STATIC
    src/features.cpp
    src/calibration.cpp
    src/controller.cpp)
add_library(conf_depth::conf_depth ALIAS draft-conf-depth-controller)
target_compile_features(draft-conf-depth-controller PUBLIC cxx_std_20)
target_include_directories(draft-conf-depth-controller PUBLIC include)
conf_depth_settings(draft-conf-depth-controller)

if(BUILD_TESTING)
    enable_testing()
    foreach(name IN ITEMS features calibration feedback controller boundaries parity allocations throughput)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE conf_depth::conf_depth)
        conf_depth_settings(test_${name})
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
endif()

if(CONF_DEPTH_BUILD_BENCH)
    add_executable(conf_depth_bench bench/conf_depth_bench.cpp)
    target_link_libraries(conf_depth_bench PRIVATE conf_depth::conf_depth)
    conf_depth_settings(conf_depth_bench)
endif()
