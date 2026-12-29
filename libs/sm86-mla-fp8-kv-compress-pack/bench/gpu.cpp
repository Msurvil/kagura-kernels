#include "common.hpp"
#include "../support/cuda.hpp"

int main() {
    if (!gpu::select_device()) return 77;
    cudaFuncAttributes attr{};
    CUDA_CHECK(mla::writer_attributes(&attr));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Writer uses %zu bytes of local memory\n", attr.localSizeBytes);
        return EXIT_FAILURE;
    }
    gpu::Buffers device(bench::capacity);
    const auto rows = bench::inputs();
    const auto stream = device.stream;
    CUDA_CHECK(cudaMemcpyAsync(device.rows, rows.data(), sizeof(rows), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(device.next, 0, sizeof(*device.next), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    constexpr int per_graph = 128;
    static_assert(bench::iterations % per_graph == 0);
    bench::header();
    for (unsigned m = 1; m <= mla::max_rows; ++m) {
        gpu::Graph replay(stream, [&] {
            for (int i = 0; i < per_graph; ++i) {
                CUDA_CHECK(mla::pack_async(device.rows, m, device.ring, bench::capacity,
                                           device.next, stream));
            }
        });
        CUDA_CHECK(cudaGraphLaunch(replay.exec, stream));
        CUDA_CHECK(cudaGraphLaunch(replay.exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bench::Samples samples{};
        for (double& ns : samples) {
            CUDA_CHECK(cudaEventRecord(start, stream));
            for (int i = 0; i < bench::iterations / per_graph; ++i) {
                CUDA_CHECK(cudaGraphLaunch(replay.exec, stream));
            }
            CUDA_CHECK(cudaEventRecord(stop, stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            ns = ms * 1e6 / bench::iterations;
        }
        bench::report(m, samples);
    }
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
}
