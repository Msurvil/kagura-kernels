#include "../support/cuda.hpp"

#include <algorithm>
#include <array>
#include <vector>

int main() {
    if (!sample::select_gpu()) return 77;
    sample::check_resources();
    constexpr int n = sample::dimension, blocks = n / 32;
    std::vector<q80::Block> weights(n * blocks), inputs(8 * blocks);
    std::vector<float> expected(8 * n), actual(8 * n);
    sample::fill(weights, 123);
    sample::fill(inputs, 456);
    sample::require(q80::reference({8, n, n}, weights, inputs, expected), "Invalid CPU shape");

    cudaStream_t stream{};
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    sample::Buffer<q80::Block> w(weights.size()), x(inputs.size());
    sample::Buffer<float> y(actual.size());
    w.upload(weights, stream);
    x.upload(inputs, stream);

    constexpr int batches = 7, iterations = 100;
    std::puts("K=N=5120, CUDA events, median of 7 batches of 100 launches");
    std::puts("M   cached_us   cached_GB/s   streaming_us   streaming_GB/s   cached/streaming");
    for (int m = 1; m <= 8; ++m) {
        const q80::Shape shape{m, n, n};
        const auto run = [&](int p) {
            CUDA_CHECK(q80::launch(shape, w.data, x.data, y.data, sample::policies[p], stream));
        };
        for (int p = 0; p < 2; ++p) {
            CUDA_CHECK(cudaMemsetAsync(y.data, 0xff, m * n * sizeof(float), stream));
            for (int i = 0; i < 10; ++i) run(p);
            y.download(std::span(actual).first(m * n), stream);
            sample::compare(actual, std::span(expected).first(m * n), shape, sample::policies[p]);
        }
        std::array<std::array<double, batches>, 2> times{};
        for (int b = 0; b < batches; ++b) {
            for (int order = 0; order < 2; ++order) {
                const int p = (order + b) % 2;
                CUDA_CHECK(cudaEventRecord(start, stream));
                for (int i = 0; i < iterations; ++i) run(p);
                CUDA_CHECK(cudaEventRecord(stop, stream));
                CUDA_CHECK(cudaEventSynchronize(stop));
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                times[p][b] = 1000.0 * ms / iterations;
            }
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        const double cached = times[0][batches / 2], streaming = times[1][batches / 2];
        std::printf("%d %11.3f %13.2f %14.3f %16.2f %17.3f\n", m,
                    cached, sample::weight_gb_per_second(cached),
                    streaming, sample::weight_gb_per_second(streaming), cached / streaming);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
}
