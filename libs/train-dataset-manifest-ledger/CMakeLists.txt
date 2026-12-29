cmake_minimum_required(VERSION 3.21)
project(train_dataset_manifest_ledger VERSION 1.0.0 LANGUAGES CXX)

option(TDML_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(TDML_BUILD_BENCH "Build the ledger benchmark" ${PROJECT_IS_TOP_LEVEL})

add_library(tdml STATIC
    src/sha256.cpp
    src/validation.cpp
    src/merkle.cpp
    src/ledger.cpp
    src/json.cpp)
add_library(tdml::tdml ALIAS tdml)
target_include_directories(tdml PUBLIC include)
target_compile_features(tdml PUBLIC cxx_std_20)
set_target_properties(tdml PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(tdml PRIVATE /W4 /permissive-)
else()
    target_compile_options(tdml PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()
if(TDML_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "TDML_SANITIZE requires GCC or Clang with ASan and UBSan")
    endif()
    target_compile_options(tdml PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(tdml PUBLIC -fsanitize=address,undefined)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        foreach(suite IN ITEMS sha256 merkle ledger validation json tamper parity allocations)
            add_executable(test_${suite} tests/test_${suite}.cpp)
            target_link_libraries(test_${suite} PRIVATE tdml::tdml)
            add_test(NAME ${suite} COMMAND test_${suite})
        endforeach()
    endif()
endif()

if(TDML_BUILD_BENCH)
    add_executable(ledger_bench bench/ledger_bench.cpp)
    target_link_libraries(ledger_bench PRIVATE tdml::tdml)
endif()
