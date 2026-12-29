cmake_minimum_required(VERSION 3.20)
project(vnni_fp32_f16_determinism_chk LANGUAGES CXX)

option(PARITY_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(PARITY_BUILD_BENCH "Build the verification benchmark" ON)
option(PARITY_ENABLE_SIMD "Build runtime-dispatched x86 kernels" ON)
include(CTest)
find_package(Threads REQUIRED)

add_library(parity STATIC
    src/kernels.cpp src/gold.cpp src/metrics.cpp src/gate.cpp src/vectors.cpp)
add_library(parity::parity ALIAS parity)
target_include_directories(parity PUBLIC include)
target_compile_features(parity PUBLIC cxx_std_20)
target_link_libraries(parity PUBLIC Threads::Threads)
if(MSVC)
    target_compile_options(parity PRIVATE /W4 /fp:strict)
    target_compile_definitions(parity PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(parity PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

if(PARITY_ENABLE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    if(MSVC)
        set(simd_flags /arch:AVX2)
        set(vnni_flags /arch:AVX2)
    else()
        set(simd_flags -mavx2 -mfma -mf16c)
        set(vnni_flags -mavx2 -mavxvnni)
    endif()
    target_sources(parity PRIVATE src/simd.cpp)
    set_source_files_properties(src/simd.cpp PROPERTIES COMPILE_OPTIONS "${simd_flags}")
    target_compile_definitions(parity PRIVATE PARITY_SIMD=1)

    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
    check_cxx_source_compiles([=[
        #include <immintrin.h>
        int main() {
            __m256i a = _mm256_set1_epi32(1);
            return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(a, a, a), 0);
        }
    ]=] PARITY_CAN_BUILD_VNNI)
    cmake_pop_check_state()
    if(PARITY_CAN_BUILD_VNNI)
        target_sources(parity PRIVATE src/vnni.cpp)
        set_source_files_properties(src/vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
        target_compile_definitions(parity PRIVATE PARITY_VNNI=1)
    endif()
endif()

if(PARITY_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "PARITY_SANITIZE requires a compiler supporting ASan and UBSan together")
    endif()
    target_compile_options(parity PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(parity PUBLIC -fsanitize=address,undefined)
endif()

if(BUILD_TESTING)
    foreach(test formats gold integer floating gemv metrics gate vectors allocations)
        add_executable(test_${test} tests/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE parity::parity)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
endif()

if(PARITY_BUILD_BENCH)
    add_executable(determinism_bench bench/determinism_bench.cpp)
    target_link_libraries(determinism_bench PRIVATE parity::parity)
endif()
