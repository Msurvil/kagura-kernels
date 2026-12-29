cmake_minimum_required(VERSION 3.21)
project(avx-q50-q40-gemv VERSION 1.0.0 LANGUAGES CXX)

option(AVXQ_ENABLE_SIMD "Build available x86 kernels" ON)
option(AVXQ_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(AVXQ_BUILD_BENCH "Build bench_q40_q50" ${PROJECT_IS_TOP_LEVEL})

add_library(avxq STATIC src/dispatch.cpp src/scalar.cpp)
add_library(avxq::avxq ALIAS avxq)
target_compile_features(avxq PUBLIC cxx_std_20)
target_include_directories(avxq PUBLIC include)

function(avxq_options target)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                           -Wshadow -ffp-contract=off)
  endif()
  if(AVXQ_SANITIZE)
    if(MSVC)
      message(FATAL_ERROR "Combined ASan and UBSan require GCC or Clang on a Unix-like platform")
    endif()
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined
                           -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()
avxq_options(avxq)

# Probe actual intrinsics. Never raise the ISA of the dispatcher or scalar code.
if(AVXQ_ENABLE_SIMD)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  if(MSVC)
    set(avx2_flags /arch:AVX2)
    set(vnni_flags /arch:AVX2)
  else()
    set(avx2_flags -mavx2 -mf16c)
    set(vnni_flags ${avx2_flags} -mavxvnni)
  endif()
  string(JOIN " " CMAKE_REQUIRED_FLAGS ${avx2_flags})
  check_cxx_source_compiles("
    #include <immintrin.h>
    int main() {
      __m256i v = _mm256_abs_epi8(_mm256_set1_epi8(-1));
      return _mm256_extract_epi32(v, 0) + int(_mm_cvtss_f32(_mm_cvtph_ps(_mm_setzero_si128())));
    }" AVXQ_HAS_AVX2)
  if(AVXQ_HAS_AVX2)
    target_sources(avxq PRIVATE src/avx2.cpp)
    set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flags}")
    target_compile_definitions(avxq PRIVATE AVXQ_HAS_AVX2=1)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
    check_cxx_source_compiles("
      #include <immintrin.h>
      int main() {
        __m256i v = _mm256_set1_epi8(1);
        return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(v, v, v), 0);
      }" AVXQ_HAS_AVXVNNI)
    if(AVXQ_HAS_AVXVNNI)
      target_sources(avxq PRIVATE src/avx_vnni.cpp)
      set_source_files_properties(src/avx_vnni.cpp PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
      target_compile_definitions(avxq PRIVATE AVXQ_HAS_AVXVNNI=1)
    endif()
  endif()
  cmake_pop_check_state()
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
  if(BUILD_TESTING)
    add_executable(test_avxq tests/test_avxq.cpp)
    target_link_libraries(test_avxq PRIVATE avxq::avxq)
    avxq_options(test_avxq)
    foreach(suite IN ITEMS formats scalar auto avx2 avx-vnni)
      add_test(NAME ${suite} COMMAND test_avxq ${suite})
      set_tests_properties(${suite} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
  endif()
endif()
if(AVXQ_BUILD_BENCH)
  add_executable(bench_q40_q50 bench/bench_q40_q50.cpp)
  target_link_libraries(bench_q40_q50 PRIVATE avxq::avxq)
  avxq_options(bench_q40_q50)
endif()
