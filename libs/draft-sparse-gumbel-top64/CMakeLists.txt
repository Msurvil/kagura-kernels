cmake_minimum_required(VERSION 3.20)
project(draft_sparse_gumbel_top64 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(draft_sparse_gumbel_top64 STATIC
    src/gumbel_top64.cpp
    src/packet.cpp
)
target_include_directories(draft_sparse_gumbel_top64 PUBLIC include)
target_compile_features(draft_sparse_gumbel_top64 PUBLIC cxx_std_20)
if(MSVC)
    target_compile_definitions(draft_sparse_gumbel_top64 PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

include(CTest)
enable_testing()

function(add_gt64_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE draft_sparse_gumbel_top64)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_gt64_test(test_splitmix tests/test_splitmix.cpp)
add_gt64_test(test_gumbel_distribution tests/test_gumbel_distribution.cpp)
add_gt64_test(test_topk tests/test_topk.cpp)
add_gt64_test(test_packet_roundtrip tests/test_packet_roundtrip.cpp)
add_gt64_test(test_packet_corruption tests/test_packet_corruption.cpp)
add_gt64_test(test_fp16_boundaries tests/test_fp16_boundaries.cpp)
add_gt64_test(test_no_alloc tests/test_no_alloc.cpp)
add_gt64_test(test_edge_cases tests/test_edge_cases.cpp)

add_executable(gumbel_top64_bench bench/gumbel_top64_bench.cpp)
target_link_libraries(gumbel_top64_bench PRIVATE draft_sparse_gumbel_top64)

include(GNUInstallDirs)
install(TARGETS draft_sparse_gumbel_top64 ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
