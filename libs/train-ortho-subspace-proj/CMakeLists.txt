cmake_minimum_required(VERSION 3.20)

project(train_ortho_subspace_proj LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(train_ortho
    src/ortho_subspace.cpp
)
add_library(train_ortho::train_ortho ALIAS train_ortho)
target_include_directories(train_ortho
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(train_ortho PRIVATE /W4 /permissive-)
else()
    target_compile_options(train_ortho PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CheckCXXCompilerFlag)
option(TRAIN_ORTHO_ENABLE_AVX2 "Enable AVX2/FMA kernels when the compiler supports them" ON)
if(TRAIN_ORTHO_ENABLE_AVX2)
    if(MSVC)
        check_cxx_compiler_flag("/arch:AVX2" TRAIN_ORTHO_MSVC_AVX2)
        if(TRAIN_ORTHO_MSVC_AVX2)
            target_compile_options(train_ortho PRIVATE /arch:AVX2)
            target_compile_definitions(train_ortho PRIVATE TRAIN_ORTHO_HAS_AVX2=1)
        endif()
    else()
        check_cxx_compiler_flag("-mavx2" TRAIN_ORTHO_HAS_MAVX2)
        check_cxx_compiler_flag("-mfma" TRAIN_ORTHO_HAS_MFMA)
        if(TRAIN_ORTHO_HAS_MAVX2 AND TRAIN_ORTHO_HAS_MFMA)
            target_compile_options(train_ortho PRIVATE -mavx2 -mfma)
            target_compile_definitions(train_ortho PRIVATE TRAIN_ORTHO_HAS_AVX2=1)
        endif()
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    function(add_ortho_test test_name source_name)
        add_executable(${test_name} ${source_name})
        target_link_libraries(${test_name} PRIVATE train_ortho::train_ortho)
        if(MSVC)
            target_compile_options(${test_name} PRIVATE /W4 /permissive- /UNDEBUG)
        else()
            target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    add_ortho_test(test_extraction tests/test_extraction.cpp)
    add_ortho_test(test_projection tests/test_projection.cpp)
    add_ortho_test(test_edge_cases tests/test_edge_cases.cpp)
    add_ortho_test(test_determinism tests/test_determinism.cpp)
    add_ortho_test(test_serialization tests/test_serialization.cpp)
    add_ortho_test(test_allocation tests/test_allocation.cpp)
    add_ortho_test(test_boundary tests/test_boundary.cpp)
endif()

add_executable(ortho_proj_bench bench/ortho_proj_bench.cpp)
target_link_libraries(ortho_proj_bench PRIVATE train_ortho::train_ortho)
if(MSVC)
    target_compile_options(ortho_proj_bench PRIVATE /W4 /permissive-)
else()
    target_compile_options(ortho_proj_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

install(TARGETS train_ortho EXPORT train_orthoTargets)
install(DIRECTORY include/ DESTINATION include)
