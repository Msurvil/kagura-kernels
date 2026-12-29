find_package(Threads REQUIRED)
add_executable(mxfp4_bench bench.cpp)
target_link_libraries(mxfp4_bench PRIVATE mxfp4 Threads::Threads)
mxfp4_target(mxfp4_bench)
