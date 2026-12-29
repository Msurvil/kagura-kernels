#include "ortho_lora/gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
using namespace ortho_lora;
namespace fs = std::filesystem;

constexpr std::size_t layers = 40;
constexpr Shape shape{4096, 4096, 8};

struct TemporaryFile {
    fs::path folder = fs::temp_directory_path() /
                      ("ortho-lora-" + std::to_string(Clock::now().time_since_epoch().count()));
    fs::path path = folder / "benchmark.gguf";

    TemporaryFile() {
        if (!fs::create_directory(folder)) throw std::runtime_error("temporary directory unavailable");
    }
    ~TemporaryFile() {
        std::error_code ignored;
        fs::remove(path, ignored);
        fs::remove(folder, ignored);
    }
};

// Check the first full-size layer against W (x - scale U (U^T x)).
double projection_error(const Layer& first, std::span<const float> w, std::span<const float> u) {
    std::vector<float> x(shape.in), y(shape.out);
    std::uint32_t seed = 42;
    for (float& v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = static_cast<float>(seed >> 8) * 0x1p-24f - 0.5f;
    }
    std::array<double, shape.rank> work{};
    matvec(first, static_cast<float>(shape.rank), w, x, y, work);
    std::vector<double> projected(x.begin(), x.end());
    for (std::size_t r = 0; r < shape.rank; ++r) {
        double dot = 0;
        for (std::size_t j = 0; j < shape.in; ++j)
            dot += static_cast<double>(x[j]) * u[j * shape.rank + r];
        for (std::size_t j = 0; j < shape.in; ++j)
            projected[j] -= 0.75 * dot * u[j * shape.rank + r];
    }
    double squares = 0;
    for (std::size_t i = 0; i < shape.out; ++i) {
        double expected = 0;
        for (std::size_t j = 0; j < shape.in; ++j)
            expected += w[i * shape.in + j] * projected[j];
        squares += (expected - y[i]) * (expected - y[i]);
    }
    const double error = std::sqrt(squares);
    if (!(error <= 1e-5)) throw std::runtime_error("projection parity failed");
    return error;
}

Adapter make_adapter(double& factor_ms, double& error) {
    Adapter result{"llama", static_cast<float>(shape.rank), {}};
    result.layers.reserve(layers);
    std::vector<float> w(shape.in * shape.out), u(shape.in * shape.rank);
    std::uint32_t seed = 1234567;
    Seconds elapsed{};
    for (std::size_t layer = 0; layer < layers; ++layer) {
        // Reuse one weight buffer and select eight distinct orthonormal columns.
        for (auto& value : w) {
            seed = seed * 1664525u + 1013904223u;
            value = (static_cast<float>(seed >> 8) - 0x1p23f) * 0x1p-28f;
        }
        for (std::size_t j = 0; j < shape.in; ++j)
            for (std::size_t r = 0; r < shape.rank; ++r) {
                const auto column = layer * shape.rank + r;
                u[j * shape.rank + r] = (std::popcount(j & column) & 1) ? -1.f/64 : 1.f/64;
            }
        auto name = "blk." + std::to_string(layer) + ".attn_q.weight";
        const auto start = Clock::now();
        result.layers.push_back(factorize(std::move(name), shape, w, u, 0.75f));
        elapsed += Clock::now() - start;
        if (layer == 0) error = projection_error(result.layers.front(), w, u);
    }
    factor_ms = elapsed.count() * 1000;
    return result;
}

void verify(const Adapter& result, const Adapter& original) {
    if (result.layers.size() != layers || result.alpha != original.alpha ||
        result.architecture != original.architecture)
        throw std::runtime_error("adapter metadata mismatch");
    for (std::size_t i = 0; i < layers; ++i) {
        const auto& x = result.layers[i];
        const auto& y = original.layers[i];
        if (x.name != y.name || x.shape != y.shape ||
            std::memcmp(x.a.data(), y.a.data(), y.a.size() * sizeof(float)) ||
            std::memcmp(x.b.data(), y.b.data(), y.b.size() * sizeof(float)))
            throw std::runtime_error("factor round trip failed");
    }
}
} // namespace

int main() try {
    double factor_ms = 0, error = 0;
    const auto adapter = make_adapter(factor_ms, error);
    const TemporaryFile temp;
    const auto bytes = write_gguf(temp.path, adapter).bytes;
    std::array<double, 5> timings{};
    for (double& t : timings) {
        const auto start = Clock::now();
        const auto report = write_gguf(temp.path, adapter);
        t = Seconds(Clock::now() - start).count();
        if (report.bytes != bytes || fs::file_size(temp.path) != bytes)
            throw std::runtime_error("inconsistent file size");
    }
    std::sort(timings.begin(), timings.end());
    verify(read_gguf(temp.path), adapter);
    const double write_seconds = timings[timings.size() / 2];
    std::cout << "FP32 layers=" << layers << " D=" << shape.in << " k=" << shape.rank << '\n'
              << std::fixed << std::setprecision(3)
              << "factorization_ms=" << factor_ms << '\n'
              << "write_ms=" << write_seconds * 1000 << '\n'
              << "write_GB/s=" << static_cast<double>(bytes) / write_seconds / 1e9 << '\n'
              << "file_size_bytes=" << bytes << '\n'
              << std::scientific << "first_layer_l2_error=" << error << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
