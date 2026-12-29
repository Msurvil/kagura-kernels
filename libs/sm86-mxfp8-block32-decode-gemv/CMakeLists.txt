cmake_minimum_required(VERSION 3.24)
project(sm86-mxfp8-block32-decode-gemv VERSION 1.0.0 LANGUAGES CXX)

include(CTest)
include(CheckLanguage)
option(MXFP8_GEMV_ENABLE_CUDA "Build the sm_86 backend when nvcc is available" ON)
option(MXFP8_GEMV_SANITIZE "Instrument host code with ASan and UBSan" OFF)
set(CMAKE_CXX_EXTENSIONS OFF)

function(mxfp8_configure target)
  target_compile_features(${target} PUBLIC cxx_std_20)
  if(MSVC)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive->"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>")
  else()
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
  endif()
  if(MXFP8_GEMV_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      message(FATAL_ERROR "The ASan/UBSan configuration requires GCC or Clang")
    endif()
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-fno-sanitize-recover=all>")
    target_link_options(${target} PRIVATE "$<$<LINK_LANGUAGE:CXX>:-fsanitize=address,undefined>")
  endif()
endfunction()

add_library(mxfp8 STATIC src/mxfp8.cpp)
target_include_directories(mxfp8 PUBLIC include)
mxfp8_configure(mxfp8)

add_executable(bench_mxfp8_decode_cpu bench/cpu.cpp)
target_link_libraries(bench_mxfp8_decode_cpu PRIVATE mxfp8)
mxfp8_configure(bench_mxfp8_decode_cpu)

if(BUILD_TESTING)
  add_executable(test_mxfp8 tests/host.cpp)
  target_link_libraries(test_mxfp8 PRIVATE mxfp8)
  mxfp8_configure(test_mxfp8)
  foreach(case IN ITEMS e4m3_all e4m3_rounding e8m0_all e8m0_encoding register_decode
                        quantize_blocks extreme_blocks nonfinite split_layout invalid_inputs
                        gemv_m1 gemv_m2 gemv_m4 gemv_m5 gemv_m8 residual)
    add_test(NAME host.${case} COMMAND test_mxfp8 ${case})
  endforeach()
endif()

if(MXFP8_GEMV_ENABLE_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES 86)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(mxfp8_cuda STATIC src/gemv.cu)
    target_link_libraries(mxfp8_cuda PUBLIC mxfp8 CUDA::cudart_static)
    set_target_properties(mxfp8_cuda PROPERTIES
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
    target_compile_options(mxfp8_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v,-warn-spills,-warn-lmem-usage,-Werror>
      $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
    mxfp8_configure(mxfp8_cuda)

    add_executable(bench_mxfp8_decode_cuda bench/cuda.cpp)
    target_link_libraries(bench_mxfp8_decode_cuda PRIVATE mxfp8_cuda)
    mxfp8_configure(bench_mxfp8_decode_cuda)
    if(BUILD_TESTING)
      add_executable(test_mxfp8_cuda tests/cuda.cpp)
      target_link_libraries(test_mxfp8_cuda PRIVATE mxfp8_cuda)
      mxfp8_configure(test_mxfp8_cuda)
      find_program(MXFP8_CUOBJDUMP cuobjdump HINTS "${CUDAToolkit_BIN_DIR}")
      if(MXFP8_CUOBJDUMP)
        add_test(NAME cuda.image COMMAND ${CMAKE_COMMAND}
          "-DINSPECT=${MXFP8_CUOBJDUMP}" "-DIMAGE=$<TARGET_FILE:mxfp8_cuda>"
          "-DNM=${CMAKE_NM}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/image.cmake")
      endif()
      foreach(case IN ITEMS codes local_bytes invalid_inputs graph no_alloc
                            parity_m1 parity_m2 parity_m4 parity_m5 parity_m8)
        add_test(NAME cuda.${case} COMMAND test_mxfp8_cuda ${case})
        set_tests_properties(cuda.${case} PROPERTIES SKIP_RETURN_CODE 77)
      endforeach()
    endif()
  else()
    message(STATUS "CUDA compiler unavailable. Building the host library, tests and benchmark.")
  endif()
endif()
