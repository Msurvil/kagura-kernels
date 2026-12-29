#include "device.hpp"
#include "report.hpp"

#include <string_view>

namespace {
struct Event {
    cudaEvent_t handle{};
    Event() { sample::cuda_check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
} // namespace

int main(int argc, char** argv) {
    using namespace sample;
    try {
        const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
        if (!quick && argc != 1) return 2;
        if (!select_device()) return 77;
        Fixture data;
        data.randomize();
        Device device;
        device.upload(data);
        Event begin, end;
        const int repeats = quick ? 10 : 100;
        std::printf("CUDA events, median of %d batches of %d calls, 5 warmups per path\n",
                    quick ? 3 : 7, repeats);
        header();
        for (int m = 1; m <= max_tokens; ++m) {
            const auto p = device.problem(m);
            for (int i = 0; i < 5; ++i) {
                device.run(p, true);
                device.run(p, false);
            }
            auto run = [&](bool fuse) {
                cuda_check(cudaEventRecord(begin.handle, device.stream));
                for (int i = 0; i < repeats; ++i) device.run(p, fuse);
                cuda_check(cudaEventRecord(end.handle, device.stream));
                cuda_check(cudaEventSynchronize(end.handle));
                float ms = 0;
                cuda_check(cudaEventElapsedTime(&ms, begin.handle, end.handle));
                return 1000.0 * ms / repeats;
            };
            if (quick) measure_pair<3>(m, run);
            else measure_pair<7>(m, run);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
