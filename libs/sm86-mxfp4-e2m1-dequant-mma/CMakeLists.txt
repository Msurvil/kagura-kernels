cmake_minimum_required(VERSION 3.20)
project(sm86_mxfp4_e2m1_dequant_mma VERSION 0.1.0 LANGUAGES CXX)

include(CheckLanguage)
check_language(CUDA)
option(MXFP4_MMA_ENABLE_CUDA "Build the sm_86 CUDA kernels when nvcc is available" ON)
option(MXFP4_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(MXFP4_ENABLE_SANITIZERS AND NOT MSVC)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(mxfp4 STATIC src/mxfp4.cpp)
target_include_directories(mxfp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(mxfp4 PUBLIC cxx_std_20)
if(MSVC)
  target_compile_options(mxfp4 PRIVATE /W4)
else()
  target_compile_options(mxfp4 PRIVATE -Wall -Wextra -Wpedantic)
endif()

set(MXFP4_CUDA_AVAILABLE OFF)
if(MXFP4_MMA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
  set(CMAKE_CUDA_ARCHITECTURES 86)
  enable_language(CUDA)
  set(MXFP4_CUDA_AVAILABLE ON)
  add_library(mxfp4_cuda STATIC src/mxfp4_cuda.cu)
  target_include_directories(mxfp4_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(mxfp4_cuda PUBLIC cuda_std_17)
  target_compile_options(mxfp4_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
  set_target_properties(mxfp4_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

add_executable(mxfp4_tests tests/mxfp4_tests.cpp)
target_link_libraries(mxfp4_tests PRIVATE mxfp4)
if(MSVC)
  target_compile_options(mxfp4_tests PRIVATE /W4)
else()
  target_compile_options(mxfp4_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(mxfp4_benchmark benchmarks/mxfp4_benchmark.cpp)
target_link_libraries(mxfp4_benchmark PRIVATE mxfp4)
if(MSVC)
  target_compile_options(mxfp4_benchmark PRIVATE /W4)
else()
  target_compile_options(mxfp4_benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
set(MXFP4_TEST_NAMES
  block_size
  e2m1_patterns
  e8m0_edges
  decode_m1_to_8
  prefill_m64_m128
  shape_5120x2304
  zero_allocation
  quantizer_roundtrip)
foreach(test_name IN LISTS MXFP4_TEST_NAMES)
  add_test(NAME ${test_name} COMMAND mxfp4_tests ${test_name})
endforeach()
add_test(NAME cpu_benchmark COMMAND mxfp4_benchmark)

if(MXFP4_CUDA_AVAILABLE)
  add_executable(mxfp4_cuda_tests tests/mxfp4_cuda_tests.cu)
  target_link_libraries(mxfp4_cuda_tests PRIVATE mxfp4_cuda mxfp4)
  target_include_directories(mxfp4_cuda_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(mxfp4_cuda_tests PRIVATE cuda_std_20)
  set_target_properties(mxfp4_cuda_tests PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  add_test(NAME cuda_mma_parity COMMAND mxfp4_cuda_tests parity)
  add_test(NAME cuda_hbm_benchmark COMMAND mxfp4_cuda_tests benchmark)
endif()

include(GNUInstallDirs)
install(TARGETS mxfp4 ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

