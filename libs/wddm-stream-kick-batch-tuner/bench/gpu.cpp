#include "wddm/cuda.hpp"
#include "report.hpp"

using namespace wddm;

namespace {

using Trials = std::array<Measurement, Tuner::window>;

// Each metric is reported at its own median. Tuning uses only plain wall times.
Measurement summarize(const Trials& plain, const Trials& instrumented) {
    const auto median = [](const Trials& trials, auto field) {
        std::array<Nanoseconds, Tuner::window> values{};
        std::transform(trials.begin(), trials.end(), values.begin(), field);
        return bench::median(values);
    };
    return {
        median(plain, [](auto m) { return m.submit_ns; }),
        median(plain, [](auto m) { return m.wall_ns; }),
        median(plain, [](auto m) { return m.polling_ns; }),
        median(plain, [](auto m) { return m.polls; }),
        {
            median(instrumented, [](auto m) { return m.gpu.busy_ns; }),
            median(instrumented, [](auto m) { return m.gpu.idle_ns; }),
            median(instrumented, [](auto m) { return m.gpu.max_gap_ns; })
        }
    };
}

} // namespace

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("usage: wddm_gpu_bench [elements]");
    const auto n = argc == 2 ? bench::argument(argv[1]) : 65'536;
    if (!cuda_device_available()) {
        std::cout << "Skipped, no compatible CUDA device or driver\n";
        return 77;
    }
    int index{};
    cudaDeviceProp props{};
    if (cudaGetDevice(&index) != cudaSuccess ||
        cudaGetDeviceProperties(&props, index) != cudaSuccess)
        throw std::runtime_error("failed to read device properties");
#ifdef _WIN32
    const char* driver = props.tccDriver ? "Windows TCC" : "Windows WDDM";
#else
    const char* driver = "non-Windows CUDA";
#endif
    std::cout << props.name << " sm_" << props.major << props.minor << ", " << driver
              << ", 40 layers, " << n << " floats, median of " << Tuner::window << '\n';

    std::array<std::unique_ptr<CudaRunner>, plans.size()> runners;
    std::array<Trials, plans.size()> plain{}, instrumented{};
    Tuner tuner;
    for (std::size_t i = 0; i < plans.size(); ++i) {
        runners[i] = std::make_unique<CudaRunner>(plans[i], n);
        for (std::size_t j = 0; j < Tuner::warmup; ++j) {
            (void)runners[i]->sample();
            (void)runners[i]->sample(true);
        }
    }
    for (std::size_t trial = 0; trial < Tuner::window; ++trial) {
        for (std::size_t j = 0; j < plans.size(); ++j) {
            const auto i = (j + trial) % plans.size();
            auto& runner = *runners[i];
            plain[i][trial] = runner.sample();
            if (!runner.matches_reference()) throw std::runtime_error("plain parity failure");
            tuner.observe(plans[i], plain[i][trial].wall_ns);
            instrumented[i][trial] = runner.sample(true);
            if (!runner.matches_reference()) throw std::runtime_error("timed parity failure");
        }
    }
    bench::header(true);
    for (std::size_t i = 0; i < plans.size(); ++i)
        bench::row(plans[i], summarize(plain[i], instrumented[i]), n);
    bench::report(tuner);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
