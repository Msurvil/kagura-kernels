cmake_minimum_required(VERSION 3.20)
project(avx-iq1s-moe VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
option(IQ1S_ENABLE_AVXVNNI "Build the optional VEX AVX-VNNI kernel when available" ON)

function(iq1s_warnings target)
    if(MSVC)
        # The activation blocks and pool counter intentionally use alignas.
        target_compile_options(${target} PRIVATE /W4 /WX /wd4324 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
    endif()
endfunction()

add_library(iq1s_moe STATIC
    src/iq1s.cpp
    src/expert.cpp
    src/moe.cpp
    src/activations.cpp
    src/avx2.cpp
    src/cpu.cpp
    src/thread_pool.cpp
)
target_include_directories(iq1s_moe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(iq1s_moe PUBLIC cxx_std_20)
target_link_libraries(iq1s_moe PRIVATE Threads::Threads)
iq1s_warnings(iq1s_moe)

# Keep AVX flags confined to the SIMD translation units.
if(MSVC)
    set(avx2_flags /arch:AVX2)
    set(vnni_flags /arch:AVX2)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        # The public header constructs the 2048-entry grid at compile time.
        target_compile_options(iq1s_moe PUBLIC /constexpr:steps2000000)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        list(APPEND vnni_flags /clang:-mavxvnni)
    endif()
else()
    # Enable the XGETBV intrinsic, guarded by the CPUID OSXSAVE check.
    set_source_files_properties(src/cpu.cpp PROPERTIES COMPILE_OPTIONS -mxsave)
    set(avx2_flags -mavx2 -mfma)
    set(vnni_flags -mavx2 -mavxvnni)
endif()
set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flags}")

# Probe the actual VEX intrinsic. The similarly named AVX-512 intrinsic may
# require EVEX and AVX-512VL, which AVX-VNNI CPUs need not support.
if(IQ1S_ENABLE_AVXVNNI)
    cmake_push_check_state(RESET)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
    check_cxx_source_compiles([=[
        #include <immintrin.h>
        int main(int argc, char **) {
            __m256i x = _mm256_set1_epi32(argc);
            return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(x, x, x), 0);
        }
    ]=] IQ1S_HAS_VEX_DPBUSD)
    cmake_pop_check_state()
endif()
if(IQ1S_ENABLE_AVXVNNI AND IQ1S_HAS_VEX_DPBUSD)
    target_sources(iq1s_moe PRIVATE src/vnni.cpp)
    set_source_files_properties(src/vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
    target_compile_definitions(iq1s_moe PRIVATE IQ1S_HAVE_AVXVNNI=1)
    message(STATUS "AVX-VNNI kernel enabled (runtime dispatch)")
else()
    message(STATUS "AVX-VNNI kernel disabled (AVX2/FMA and scalar available)")
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(iq1s_moe_tests tests/test_main.cpp)
    target_link_libraries(iq1s_moe_tests PRIVATE iq1s_moe)
    target_include_directories(iq1s_moe_tests PRIVATE src)
    if(IQ1S_ENABLE_AVXVNNI AND IQ1S_HAS_VEX_DPBUSD)
        target_compile_definitions(iq1s_moe_tests PRIVATE IQ1S_HAVE_AVXVNNI=1)
    endif()
    iq1s_warnings(iq1s_moe_tests)
    add_test(NAME iq1s_moe_unit COMMAND iq1s_moe_tests)

    add_executable(iq1s_expert_tests tests/test_expert.cpp tests/allocations.cpp)
    target_link_libraries(iq1s_expert_tests PRIVATE iq1s_moe)
    iq1s_warnings(iq1s_expert_tests)
    add_test(NAME iq1s_expert_view COMMAND iq1s_expert_tests)
endif()

add_executable(iq1s_moe_bench bench/bench_moe.cpp)
target_link_libraries(iq1s_moe_bench PRIVATE iq1s_moe)
iq1s_warnings(iq1s_moe_bench)
