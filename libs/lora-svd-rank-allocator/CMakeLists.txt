cmake_minimum_required(VERSION 3.20)
project(lora_svd_rank_allocator VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(ENABLE_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(lora_svd STATIC
    src/matrix.cpp
    src/gemm_scalar.cpp
    src/gemm_avx2.cpp
    src/rsvd.cpp
    src/allocator.cpp
)
target_include_directories(lora_svd PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(lora_svd PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(lora_svd PRIVATE /W4)
    set_source_files_properties(src/gemm_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    target_compile_options(lora_svd PRIVATE -Wall -Wextra -Wpedantic)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86|X86|amd64|AMD64|x86_64")
        set_source_files_properties(src/gemm_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
endif()
if(ENABLE_SANITIZERS AND NOT MSVC)
    target_compile_options(lora_svd PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(lora_svd PUBLIC -fsanitize=address,undefined)
endif()

add_executable(lora_allocator app/lora_allocator.cpp)
target_link_libraries(lora_allocator PRIVATE lora_svd)
add_executable(test_lora_svd tests/test_lora_svd.cpp)
target_link_libraries(test_lora_svd PRIVATE lora_svd)
add_executable(bench_lora_svd bench/bench_lora_svd.cpp)
target_link_libraries(bench_lora_svd PRIVATE lora_svd)
if(MSVC)
    target_compile_options(lora_allocator PRIVATE /W4)
    target_compile_options(test_lora_svd PRIVATE /W4)
    target_compile_options(bench_lora_svd PRIVATE /W4)
else()
    target_compile_options(lora_allocator PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(test_lora_svd PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(bench_lora_svd PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(ENABLE_SANITIZERS AND NOT MSVC)
    foreach(target lora_allocator test_lora_svd bench_lora_svd)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
    set(TEST_NAMES
        singular_value_recovery
        qr_orthogonality
        gemm_scalar_avx2_parity
        allocator_dp_optimality
        edge_zero_budget
        edge_zero_delta
        rank_deficient
        allocation_reports
    )
    foreach(test_name IN LISTS TEST_NAMES)
        add_test(NAME ${test_name} COMMAND test_lora_svd ${test_name})
    endforeach()
endif()
