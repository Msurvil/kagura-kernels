cmake_minimum_required(VERSION 3.21)
project(ddr5-nt-store-promo-memcpy VERSION 1.0.0 LANGUAGES CXX)

option(DDR5_ENABLE_AVX2 "Build runtime-dispatched AVX2 kernels on x86" ON)
option(DDR5_BUILD_BENCHMARK "Build the promotion benchmark" ${PROJECT_IS_TOP_LEVEL})
set(CMAKE_CXX_EXTENSIONS OFF)

function(ddr5_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

add_library(ddr5_promo_memcpy STATIC src/promo_memcpy.cpp)
add_library(ddr5::promo_memcpy ALIAS ddr5_promo_memcpy)
target_compile_features(ddr5_promo_memcpy PUBLIC cxx_std_20)
target_include_directories(ddr5_promo_memcpy PUBLIC include)
ddr5_warnings(ddr5_promo_memcpy)

if(DDR5_ENABLE_AVX2)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("
        #if !(defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) || defined(_M_ARM64EC)
        #error Non-x86 target
        #endif
        int main() { return 0; }" DDR5_X86)
endif()

if(DDR5_ENABLE_AVX2 AND DDR5_X86)
    target_sources(ddr5_promo_memcpy PRIVATE src/copy_avx2.cpp)
    target_compile_definitions(ddr5_promo_memcpy PRIVATE DDR5_AVX2_KERNELS)
    if(MSVC)
        set_source_files_properties(src/copy_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        # Only the private kernel TU gets ISA flags. The copy uses no dot products.
        set_source_files_properties(src/copy_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mfma;-mavxvnni")
    endif()
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(promo_tests tests/copy_tests.cpp tests/guard_pages.cpp)
    target_link_libraries(promo_tests PRIVATE ddr5::promo_memcpy Threads::Threads)
    ddr5_warnings(promo_tests)
    if(DDR5_ENABLE_AVX2 AND DDR5_X86)
        target_compile_definitions(promo_tests PRIVATE DDR5_TEST_AVX2)
    endif()
    foreach(test IN ITEMS dispatch contract boundaries alignment_matrix adjacent_ranges
                          bit_patterns random_sizes expert_blobs guard_pages publication)
        add_test(NAME ${test} COMMAND promo_tests ${test})
    endforeach()

    add_executable(promo_alloc_test tests/zero_alloc.cpp)
    target_link_libraries(promo_alloc_test PRIVATE ddr5::promo_memcpy)
    ddr5_warnings(promo_alloc_test)
    add_test(NAME zero_allocations COMMAND promo_alloc_test)
endif()

if(DDR5_BUILD_BENCHMARK)
    add_executable(promo_bench bench/promo_bench.cpp)
    target_link_libraries(promo_bench PRIVATE ddr5::promo_memcpy)
    ddr5_warnings(promo_bench)
endif()
