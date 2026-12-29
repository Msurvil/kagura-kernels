cmake_minimum_required(VERSION 3.20)
project(avx-q41-q51-gemv VERSION 1.0.0 LANGUAGES CXX)

option(QGEMV_ENABLE_SIMD "Build supported x86 kernels" ON)
option(QGEMV_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(QGEMV_BUILD_BENCH "Build the single-threaded benchmark" ON)

add_library(avx-q41-q51-gemv STATIC src/dispatch.cpp src/blocks.cpp src/scalar.cpp)
add_library(qgemv::qgemv ALIAS avx-q41-q51-gemv)
target_include_directories(avx-q41-q51-gemv PUBLIC include)
target_compile_features(avx-q41-q51-gemv PUBLIC cxx_std_20)

function(qgemv_configure target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    if(QGEMV_SANITIZE)
        if(MSVC)
            message(FATAL_ERROR "Use GCC or Clang for the combined ASan + UBSan build")
        endif()
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer
                               -fno-sanitize-recover=all)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()
qgemv_configure(avx-q41-q51-gemv)

# Only the two kernel translation units may assume extended instruction sets.
if(QGEMV_ENABLE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|i.86|x86)$")
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    if(MSVC)
        set(avx2_flags /arch:AVX2)
        set(vnni_flags /arch:AVX2)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list(APPEND vnni_flags /clang:-mavxvnni)
        endif()
    else()
        set(avx2_flags -mavx2 -mfma -mf16c)
        set(vnni_flags ${avx2_flags} -mavxvnni)
    endif()
    cmake_push_check_state(RESET)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${avx2_flags})
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256i x = _mm256_set1_epi16(1);
            __m256 a = _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_maddubs_epi16(x, x)));
            return _mm256_movemask_ps(_mm256_fmadd_ps(a, a, a));
        }" QGEMV_HAS_AVX2)
    if(QGEMV_HAS_AVX2)
        target_sources(avx-q41-q51-gemv PRIVATE src/avx2.cpp)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flags}")
        target_compile_definitions(avx-q41-q51-gemv PRIVATE QGEMV_HAS_AVX2=1)

        string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                __m256i a = _mm256_set1_epi32(1);
                return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(a, a, a), 0);
            }" QGEMV_HAS_VNNI)
        if(QGEMV_HAS_VNNI)
            target_sources(avx-q41-q51-gemv PRIVATE src/avx_vnni.cpp)
            set_source_files_properties(src/avx_vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
            target_compile_definitions(avx-q41-q51-gemv PRIVATE QGEMV_HAS_VNNI=1)
        endif()
    endif()
    cmake_pop_check_state()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_q41_q51 tests/test.cpp)
    target_link_libraries(test_q41_q51 PRIVATE qgemv::qgemv)
    qgemv_configure(test_q41_q51)
    foreach(suite IN ITEMS blocks dispatch scalar avx2 avx-vnni)
        add_test(NAME ${suite} COMMAND test_q41_q51 ${suite})
        set_tests_properties(${suite} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()
if(QGEMV_BUILD_BENCH)
    add_executable(bench_q41_q51 bench/bench.cpp)
    target_link_libraries(bench_q41_q51 PRIVATE qgemv::qgemv)
    qgemv_configure(bench_q41_q51)
endif()
