cmake_minimum_required(VERSION 3.20)

project(vnni_table_mxfp8_row_dequant VERSION 1.0.0 LANGUAGES CXX)

include(CheckCXXCompilerFlag)
include(CTest)

add_library(vnni_table_mxfp8_row_dequant
    src/cpuid.cpp
    src/dequant.cpp
    src/dequant_scalar.cpp
    src/kernel_avx2.cpp
    src/kernel_vnni.cpp
)
add_library(vnni_table_mxfp8::row_dequant ALIAS vnni_table_mxfp8_row_dequant)

target_compile_features(vnni_table_mxfp8_row_dequant PUBLIC cxx_std_20)
target_include_directories(vnni_table_mxfp8_row_dequant
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:include>)
set_target_properties(vnni_table_mxfp8_row_dequant PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_options(vnni_table_mxfp8_row_dequant PRIVATE /W4)
    set_source_files_properties(src/kernel_avx2.cpp src/kernel_vnni.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    target_compile_options(vnni_table_mxfp8_row_dequant PRIVATE
        -Wall -Wextra -Wpedantic)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "[xX]86|AMD64|amd64")
        set_source_files_properties(src/kernel_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        check_cxx_compiler_flag("-mavxvnni" VNNI_FLAG_SUPPORTED)
        if(VNNI_FLAG_SUPPORTED)
            set_source_files_properties(src/kernel_vnni.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mavxvnni")
        else()
            set_source_files_properties(src/kernel_vnni.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        endif()
    endif()
endif()

add_executable(vnni_table_mxfp8_tests tests/test_main.cpp)
target_link_libraries(vnni_table_mxfp8_tests PRIVATE vnni_table_mxfp8_row_dequant)
target_compile_features(vnni_table_mxfp8_tests PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(vnni_table_mxfp8_tests PRIVATE /W4)
else()
    target_compile_options(vnni_table_mxfp8_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(vnni_table_mxfp8_bench bench/bench.cpp)
target_link_libraries(vnni_table_mxfp8_bench PRIVATE vnni_table_mxfp8_row_dequant)
target_compile_features(vnni_table_mxfp8_bench PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(vnni_table_mxfp8_bench PRIVATE /W4)
else()
    target_compile_options(vnni_table_mxfp8_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING)
    foreach(test_name IN ITEMS
        decode_all_256
        subnormal_exact
        scale_exponents
        scalar_avx2_parity
        bf16_parity
        weighted_gather
        shape_edges
        zero_alloc
        repeated_indices
        weighted_vector_parity)
        add_test(NAME ${test_name}
            COMMAND vnni_table_mxfp8_tests --case ${test_name})
    endforeach()
endif()

include(GNUInstallDirs)
install(TARGETS vnni_table_mxfp8_row_dequant
    EXPORT vnni_table_mxfp8Targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT vnni_table_mxfp8Targets
    NAMESPACE vnni_table_mxfp8::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vnni_table_mxfp8)
