#include <mxfp4/repacker.hpp>

#include "../tests/synthetic.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;
using namespace mxfp4;
constexpr std::size_t H = 5120;
constexpr std::size_t I = 2304;
constexpr std::size_t samples = 11;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void run(std::size_t rows, std::size_t cols, bool packed, Backend backend) {
    const auto fixture = synthetic::matrix(rows, cols, packed);
    MemoryReader source(fixture);
    Mxfp4Repacker plan(source, {false, false, backend});
    const std::size_t blocks = rows * cols / 32;
    if (plan.output_size() != blocks * 17) throw std::runtime_error("wrong output size");
    synthetic::Buffer result(blocks * 17);

    auto repack = [&] {
        MemoryWriter writer(result);
        plan.repack(writer);
        if (writer.written() != result.size()) throw std::runtime_error("short output");
    };
    repack();
    std::array<double, samples> times{};
    for (auto& time : times) {
        const auto start = Clock::now();
        repack();
        time = elapsed_ms(start);
    }
    std::sort(times.begin(), times.end());
    const auto ms = times[samples / 2];

    MemoryReader output(result);
    const auto start = Clock::now();
    plan.verify(output);
    const auto verify_ms = elapsed_ms(start);
    const auto input_bytes = blocks * (packed ? 17 : 33);
    std::cout << rows << 'x' << cols << ' ' << (packed ? "U8" : "I8") << ' '
              << (packed ? "copy" : plan.backend() == Backend::avx2 ? "avx2" : "scalar")
              << "  " << ms << " ms  " << input_bytes / (ms * 1e6) << " GB/s in  "
              << result.size() / (ms * 1e6) << " GB/s out  "
              << "verify " << verify_ms << " ms  bit-exact\n";
}

} // namespace

int main() try {
    std::cout << "Median of " << samples << " in-memory repacks after one warm-up, "
              << H * I << " weights per case\n" << std::fixed << std::setprecision(3);
    for (auto rows : {H, I}) {
        const auto cols = H * I / rows;
        run(rows, cols, false, Backend::scalar);
        if (avx2_available()) run(rows, cols, false, Backend::avx2);
        run(rows, cols, true, Backend::automatic);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Benchmark failed: " << error.what() << '\n';
    return 1;
}
