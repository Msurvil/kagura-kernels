cmake_minimum_required(VERSION 3.20)
project(data-minhash-lsh-dedup LANGUAGES CXX)

option(DATA_MINHASH_ENABLE_AVX2 "Enable AVX2 MinHash implementation" ON)
option(DATA_MINHASH_BUILD_TESTS "Build tests" ON)
option(DATA_MINHASH_BUILD_BENCH "Build benchmark" ON)

add_library(data-minhash-lsh-dedup STATIC
  src/hash.cpp
  src/bloom_filter.cpp
  src/minhash.cpp
  src/deduplicator.cpp)
target_include_directories(data-minhash-lsh-dedup PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(data-minhash-lsh-dedup PUBLIC cxx_std_20)
if(MSVC)
  target_compile_definitions(data-minhash-lsh-dedup PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  if(DATA_MINHASH_ENABLE_AVX2)
    target_compile_options(data-minhash-lsh-dedup PRIVATE /arch:AVX2)
  endif()
elseif(DATA_MINHASH_ENABLE_AVX2 AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(data-minhash-lsh-dedup PRIVATE -mavx2)
endif()

if(DATA_MINHASH_BUILD_TESTS)
  enable_testing()
  file(GLOB TEST_SOURCES CONFIGURE_DEPENDS tests/test_*.cpp)
  foreach(test_source IN LISTS TEST_SOURCES)
    get_filename_component(test_name ${test_source} NAME_WE)
    add_executable(${test_name} ${test_source})
    target_link_libraries(${test_name} PRIVATE data-minhash-lsh-dedup)
    if(MSVC)
      target_compile_options(${test_name} PRIVATE /UNDEBUG)
    else()
      target_compile_options(${test_name} PRIVATE -UNDEBUG)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
endif()

if(DATA_MINHASH_BUILD_BENCH)
  add_executable(minhash_dedup_bench bench/minhash_dedup_bench.cpp)
  target_link_libraries(minhash_dedup_bench PRIVATE data-minhash-lsh-dedup)
endif()
