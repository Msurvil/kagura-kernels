cmake_minimum_required(VERSION 3.21)
project(crc32c-xxh3-checksum VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CHECKSUM_ENABLE_X86 "Enable runtime dispatch on x86-64" ON)
option(CHECKSUM_BUILD_BENCHMARK "Build bench_checksum" ${PROJECT_IS_TOP_LEVEL})
option(CHECKSUM_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(CHECKSUM_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "CHECKSUM_SANITIZE requires GCC or Clang with -fsanitize support")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(checksum STATIC
    src/dispatch.cpp
    src/crc32c.cpp
    src/fast_hash.cpp
    src/crc32c_sse42.cpp
    src/fast_hash_avx2.cpp)
add_library(checksum::checksum ALIAS checksum)
target_compile_features(checksum PUBLIC cxx_std_20)
target_include_directories(checksum PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(CHECKSUM_ENABLE_X86)
    target_compile_definitions(checksum PRIVATE CHECKSUM_ENABLE_X86=1)
    # GCC and Clang use per-function target attributes. Keep the MSVC
    # AVX2 code generation flag local to the dispatched kernel as well.
    if(MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x64|X64|AMD64)$")
        set_source_files_properties(src/fast_hash_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
endif()

function(checksum_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:preprocessor)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
endfunction()
checksum_warnings(checksum)
if(MSVC)
    target_compile_options(checksum PRIVATE /constexpr:steps2000000)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(test_checksum tests/test_checksum.cpp)
        target_link_libraries(test_checksum PRIVATE checksum::checksum)
        target_compile_definitions(test_checksum PRIVATE $<$<BOOL:${CHECKSUM_ENABLE_X86}>:TEST_X86>)
        checksum_warnings(test_checksum)
        foreach(suite IN ITEMS crc parity streaming combine fast dispatch)
            add_test(NAME checksum.${suite} COMMAND test_checksum ${suite})
        endforeach()
    endif()
endif()

if(CHECKSUM_BUILD_BENCHMARK)
    add_executable(bench_checksum bench/bench_checksum.cpp)
    target_link_libraries(bench_checksum PRIVATE checksum::checksum)
    checksum_warnings(bench_checksum)
endif()
