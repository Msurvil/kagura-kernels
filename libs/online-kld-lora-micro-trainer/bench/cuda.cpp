#include "../support/device.hpp"

namespace {
using namespace example;

struct Event {
    cudaEvent_t event{};
    Event() { cuda_check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void measure(int rank, Loss loss, const char* name) {
    const Data data({64, 256, 8192, rank, 1.0});
    const auto opt = schedule();
    {
        GpuRun warmup(data);
        for (int i = 1; i <= 5; ++i) warmup.step(loss, opt, i);
        cuda_check(cudaDeviceSynchronize());
    }

    GpuRun run(data);
    Event start, end;
    double elapsed = 0;
    std::cout << name << " r=" << rank << "  loss[0]=" << run.evaluate(loss);
    constexpr int group = 20;
    static_assert(training_steps % group == 0);
    for (int i = 0; i < training_steps; i += group) {
        cuda_check(cudaEventRecord(start.event));
        for (int j = 1; j <= group; ++j) run.step(loss, opt, i + j);
        cuda_check(cudaEventRecord(end.event));
        cuda_check(cudaEventSynchronize(end.event));
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, start.event, end.event));
        elapsed += ms;
        std::cout << "  loss[" << i + group << "]=" << run.evaluate(loss);
    }
    std::cout << "  " << elapsed / training_steps << " ms/step\n";
}
} // namespace

int main() try {
    if (!device_available()) return 77;
    gpu::verify_no_local_memory();
    std::cout << "FP32 64x256->8192, " << training_steps << " steps, localSizeBytes=0\n";
    for (int rank : {16, 32, 64}) {
        measure(rank, Loss::ForwardKL, "ForwardKL");
        measure(rank, Loss::ReverseKL, "ReverseKL");
        measure(rank, Loss::JSD, "JSD");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
