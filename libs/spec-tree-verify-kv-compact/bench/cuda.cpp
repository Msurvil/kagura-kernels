#include "../support/cuda_device.hpp"
#include "../support/workload.hpp"

int main() {
    if (!select_device()) {
        return 77;
    }
    using namespace spec_tree_kv;
    constexpr int iterations = 2000;
    const auto plan = workload::make_plan();
    cudaStream_t stream{};
    cudaEvent_t start{}, stop{};
    cuda_check(cudaStreamCreate(&stream));
    cuda_check(cudaEventCreate(&start));
    cuda_check(cudaEventCreate(&stop));
    for (auto width : workload::widths) {
        const auto bytes = workload::capacity * width;
        void* pool = nullptr;
        cuda_check(cudaMalloc(&pool, bytes));
        cuda_check(cudaMemsetAsync(pool, 0x55, bytes, stream));
        const auto run = [&] {
            cuda_check(compact_kv_slots_async(pool, bytes, width, plan, stream));
        };
        for (int i = 0; i < 100; ++i) {
            run();
        }
        std::array<double, workload::batches> times{};
        for (auto& time : times) {
            cuda_check(cudaEventRecord(start, stream));
            for (int i = 0; i < iterations; ++i) {
                run();
            }
            cuda_check(cudaEventRecord(stop, stream));
            cuda_check(cudaEventSynchronize(stop));
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, start, stop));
            time = 1000.0 * ms / iterations;
        }
        std::printf("CUDA compact slot_bytes=%zu moves=%zu  %.3f us\n",
                    width, plan.move_count(), workload::median(times));
        cuda_check(cudaFree(pool));
    }
    cuda_check(cudaEventDestroy(start));
    cuda_check(cudaEventDestroy(stop));
    cuda_check(cudaStreamDestroy(stream));
}
