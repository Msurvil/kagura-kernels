cmake_minimum_required(VERSION 3.20)
project(opt-cpu-8bit-adamw-avx2 LANGUAGES CXX)

option(OPT8BIT_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(OPT8BIT_BENCH "Build the throughput benchmark" ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

if(OPT8BIT_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "Use GCC or Clang for the combined ASan/UBSan build")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
                        -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

add_library(opt8bit STATIC
    src/quantization.cpp
    src/optimizer.cpp
    src/kernels.cpp
    src/reference.cpp)
add_library(opt8bit::opt8bit ALIAS opt8bit)
target_compile_features(opt8bit PUBLIC cxx_std_20)
target_include_directories(opt8bit PUBLIC include)
target_link_libraries(opt8bit PRIVATE Threads::Threads)
if(MSVC)
    target_compile_options(opt8bit PRIVATE /W4 /arch:AVX2 /fp:precise)
else()
    target_compile_options(opt8bit PRIVATE -Wall -Wextra -Wpedantic -mavx2 -mfma -ffp-contract=off)
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(name IN ITEMS quantization reference kernels bf16 determinism boundaries
                          allocations quadratic logistic)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE opt8bit)
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
endif()

if(OPT8BIT_BENCH)
    add_executable(opt8bit_bench bench/opt8bit_bench.cpp)
    target_link_libraries(opt8bit_bench PRIVATE opt8bit)
endif()
