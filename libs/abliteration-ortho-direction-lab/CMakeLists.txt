cmake_minimum_required(VERSION 3.20)
project(ortho_lab VERSION 1.0.0 LANGUAGES CXX)

option(ORTHO_ENABLE_AVX2 "Build a runtime-dispatched AVX2/FMA kernel on x86" ON)
option(ORTHO_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off $<$<CONFIG:Release>:-O3>)
endif()
if(ORTHO_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "ORTHO_SANITIZE requires GCC or Clang with ASan and UBSan")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(ortho STATIC
    src/analysis.cpp
    src/basis.cpp
    src/kernels.cpp
    src/matrix.cpp
    src/projection.cpp)
target_include_directories(ortho PUBLIC include)
target_compile_features(ortho PUBLIC cxx_std_20)

if(ORTHO_ENABLE_AVX2)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("
        #if !(defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)) || defined(_M_ARM64EC)
        #error Target is not x86
        #endif
        int main() { return 0; }" ORTHO_X86)
    if(ORTHO_X86)
        target_sources(ortho PRIVATE src/kernels_avx2.cpp)
        target_compile_definitions(ortho PRIVATE ORTHO_HAS_AVX2)
        if(MSVC)
            set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        else()
            set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        endif()
    endif()
endif()

add_executable(ortho_lab src/main.cpp)
target_link_libraries(ortho_lab PRIVATE ortho)
add_executable(bench_ortho_lab bench/bench.cpp)
target_link_libraries(bench_ortho_lab PRIVATE ortho)

include(CTest)
if(BUILD_TESTING)
    add_executable(ortho_tests tests/tests.cpp)
    target_link_libraries(ortho_tests PRIVATE ortho)
    foreach(name IN ITEMS mean_screening whitening pca gram_schmidt degeneracy
            right_projection left_projection idempotence energy lora dispatch parity
            invalid_input matrix_io)
        add_test(NAME ${name} COMMAND ortho_tests ${name})
    endforeach()
    set_tests_properties(parity PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME cli_export COMMAND ${CMAKE_COMMAND}
        -DLAB=$<TARGET_FILE:ortho_lab> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.cmake)
endif()
