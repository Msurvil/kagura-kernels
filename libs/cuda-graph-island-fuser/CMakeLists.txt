cmake_minimum_required(VERSION 3.24)
project(cuda_graph_island_fuser VERSION 1.0.0 LANGUAGES CXX)

include(CTest)
include(CheckLanguage)
option(GRAPH_FUSER_ENABLE_CUDA "Build CUDA targets when nvcc is available" ON)
option(GRAPH_FUSER_SANITIZE "Instrument host C++ targets with ASan and UBSan" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

function(fuser_target target)
  if(MSVC)
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/W4>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
  else()
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wpedantic>)
  endif()
  if(GRAPH_FUSER_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      message(FATAL_ERROR "ASan + UBSan require GCC or Clang on this build")
    endif()
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
    target_link_options(${target} PRIVATE
      $<$<LINK_LANGUAGE:CXX>:-fsanitize=address,undefined>
      $<$<LINK_LANGUAGE:CUDA>:-Xcompiler=-fsanitize=address>
      $<$<LINK_LANGUAGE:CUDA>:-Xcompiler=-fsanitize=undefined>)
  endif()
endfunction()

add_library(graph_fuser STATIC src/topology.cpp src/replay.cpp)
target_include_directories(graph_fuser PUBLIC include)
target_compile_features(graph_fuser PUBLIC cxx_std_20)
fuser_target(graph_fuser)

add_executable(bench_graph_fuser bench/bench_graph_fuser.cpp)
target_link_libraries(bench_graph_fuser PRIVATE graph_fuser)
fuser_target(bench_graph_fuser)

if(BUILD_TESTING)
  add_executable(graph_fuser_tests tests/graph_fuser_tests.cpp)
  target_link_libraries(graph_fuser_tests PRIVATE graph_fuser)
  fuser_target(graph_fuser_tests)
  foreach(case IN ITEMS topology hazards equivalence updates invalid_graph allocation_audit host_barriers invalid_plan)
    add_test(NAME ${case} COMMAND graph_fuser_tests ${case})
  endforeach()
endif()

if(GRAPH_FUSER_ENABLE_CUDA)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    set(CMAKE_CUDA_ARCHITECTURES 86)
    add_library(graph_fuser_cuda STATIC cuda/graph_fuser.cu)
    target_include_directories(graph_fuser_cuda PUBLIC cuda)
    target_link_libraries(graph_fuser_cuda PUBLIC graph_fuser)
    fuser_target(graph_fuser_cuda)

    add_executable(bench_graph_fuser_cuda bench/bench_graph_fuser_cuda.cu)
    target_link_libraries(bench_graph_fuser_cuda PRIVATE graph_fuser_cuda)
    fuser_target(bench_graph_fuser_cuda)
    if(BUILD_TESTING)
      add_test(NAME cuda_replay_equivalence COMMAND bench_graph_fuser_cuda --verify)
      set_tests_properties(cuda_replay_equivalence PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  else()
    message(STATUS "CUDA compiler unavailable, building CPU targets only")
  endif()
endif()
