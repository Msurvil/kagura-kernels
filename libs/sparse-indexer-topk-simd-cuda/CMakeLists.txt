cmake_minimum_required(VERSION 3.20)

project(sparse-indexer-topk-simd-cuda VERSION 0.1.0 LANGUAGES CXX)

include(CheckLanguage)
check_language(CUDA)
option(SPARSE_IDX_ENABLE_CUDA "Build the optional CUDA sm_86 backend" ON)
option(SPARSE_IDX_ENABLE_SANITIZERS "Enable AddressSanitizer and UBSan" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_ARCHITECTURES 86)

if(SPARSE_IDX_ENABLE_SANITIZERS AND NOT MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(sparse_indexer_avx2 OBJECT src/indexer_avx2.cpp)
target_include_directories(sparse_indexer_avx2 PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(sparse_indexer_avx2 PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_library(sparse_indexer STATIC src/indexer.cpp
  $<TARGET_OBJECTS:sparse_indexer_avx2>)
target_include_directories(sparse_indexer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(sparse_indexer PUBLIC cxx_std_20)
target_compile_definitions(sparse_indexer PUBLIC SPARSE_IDX_TOP_K=2048
  SPARSE_IDX_BLOCK_SIZE=64)

if(MSVC)
  target_compile_options(sparse_indexer PRIVATE /W4)
  target_compile_options(sparse_indexer_avx2 PRIVATE /W4 /arch:AVX2)
else()
  target_compile_options(sparse_indexer PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(sparse_indexer_avx2 PRIVATE -Wall -Wextra -Wpedantic
    -mavx2 -mfma)
endif()

set(SPARSE_IDX_HAS_CUDA OFF)
if(SPARSE_IDX_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(SPARSE_IDX_HAS_CUDA ON)
  add_library(sparse_indexer_cuda OBJECT src/cuda_indexer.cu)
  target_include_directories(sparse_indexer_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(sparse_indexer_cuda PROPERTIES
    CUDA_ARCHITECTURES 86 CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
    CUDA_EXTENSIONS NO)
  target_compile_options(sparse_indexer_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
  target_sources(sparse_indexer PRIVATE $<TARGET_OBJECTS:sparse_indexer_cuda>)
  target_compile_definitions(sparse_indexer PUBLIC SPARSE_IDX_HAS_CUDA=1)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(sparse_indexer PUBLIC CUDA::cudart)
else()
  target_compile_definitions(sparse_indexer PUBLIC SPARSE_IDX_HAS_CUDA=0)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(sparse_indexer_tests tests/test_indexer.cpp)
  target_link_libraries(sparse_indexer_tests PRIVATE sparse_indexer)
  target_compile_features(sparse_indexer_tests PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(sparse_indexer_tests PRIVATE /W4)
  else()
    target_compile_options(sparse_indexer_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()

  add_test(NAME scalar_exact_64 COMMAND sparse_indexer_tests exact_64)
  add_test(NAME scalar_exact_512 COMMAND sparse_indexer_tests exact_512)
  add_test(NAME avx2_exact_4096 COMMAND sparse_indexer_tests exact_4096)
  add_test(NAME avx2_exact_32768 COMMAND sparse_indexer_tests exact_32768)
  add_test(NAME scalar_avx2_tie_parity COMMAND sparse_indexer_tests parity)
  add_test(NAME two_stage_structured_recall COMMAND sparse_indexer_tests recall)
  add_test(NAME short_context_padding COMMAND sparse_indexer_tests padding)
  add_test(NAME zero_allocation_hot_path COMMAND sparse_indexer_tests allocation)
  add_test(NAME external_workspace_arena COMMAND sparse_indexer_tests external)

  add_executable(sparse_indexer_benchmark benchmarks/cpu_benchmark.cpp)
  target_link_libraries(sparse_indexer_benchmark PRIVATE sparse_indexer)
  target_compile_features(sparse_indexer_benchmark PRIVATE cxx_std_20)
  add_test(NAME cpu_avx2_latency_benchmark COMMAND sparse_indexer_benchmark)

  if(SPARSE_IDX_HAS_CUDA)
    add_executable(sparse_indexer_cuda_tests tests/test_cuda.cu)
    target_link_libraries(sparse_indexer_cuda_tests PRIVATE sparse_indexer CUDA::cudart)
    set_target_properties(sparse_indexer_cuda_tests PROPERTIES
      CUDA_ARCHITECTURES 86 CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    target_compile_options(sparse_indexer_cuda_tests PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
    add_test(NAME cuda_exact_tie_parity COMMAND sparse_indexer_cuda_tests exact)
    add_test(NAME cuda_two_stage_graph_capture COMMAND sparse_indexer_cuda_tests graph)
    add_test(NAME cuda_3090_latency_benchmark COMMAND sparse_indexer_cuda_tests latency)
  endif()
endif()

install(TARGETS sparse_indexer ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
install(FILES LICENSE README.md DESTINATION share/doc/sparse-indexer-topk-simd-cuda)
