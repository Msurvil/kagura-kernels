#include "ocs/metrics.hpp"
#include "ocs/split.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t rows = 2304, cols = 5120;
constexpr std::size_t injected = (cols + 99) / 100;
constexpr unsigned seed = 20261229;

float sample(std::mt19937& rng) {
    return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
}

struct Dataset {
    std::vector<float> w, x, reference;
    std::vector<std::uint32_t> hot;

    Dataset() : w(rows * cols), x(cols), reference(rows) {
        std::mt19937 rng(seed);
        std::array<float, cols> amplitude;
        amplitude.fill(1.0f);
        while (hot.size() < injected) {
            const auto j = static_cast<std::uint32_t>(rng() % cols);
            if (amplitude[j] != 1.0f) continue;
            amplitude[j] = 20.f + 30.f * static_cast<float>(hot.size()) / (injected - 1);
            hot.push_back(j);
        }
        std::sort(hot.begin(), hot.end());
        for (auto& v : x) v = sample(rng);
        for (std::size_t i = 0; i < rows; ++i) {
            double dot = 0;
            for (std::size_t j = 0; j < cols; ++j) {
                const float v = sample(rng) * amplitude[j];
                w[i * cols + j] = v;
                dot += static_cast<double>(v) * x[j];
            }
            reference[i] = static_cast<float>(dot);
        }
    }

    ocs::MatrixView matrix() const { return {w, rows, cols}; }
};

struct Result {
    double pct;
    std::size_t count, bytes;
    double pack_ms, gemv_ms, gb_s;
    ocs::Quality weights, output;
};

Result benchmark(const Dataset& data, const ocs::Channels& map, double pct) {
    const auto packed = ocs::repack(data.matrix(), map);
    const auto k = map.outlier_indices().size();
    std::vector<float> a(k), b(cols - k), y(rows), scalar(rows);
    ocs::split_channels(map, data.x, a, b);
    ocs::split_gemv(packed, a, b, scalar, ocs::Kernel::scalar);
    ocs::split_gemv(packed, a, b, y);
    if (std::memcmp(y.data(), scalar.data(), rows * sizeof(float)) != 0)
        throw std::runtime_error("full-size GEMV parity failure");

    std::array<double, 5> pack_ms{};
    for (auto& ms : pack_ms) {
        const auto start = Clock::now();
        const auto copy = ocs::repack(data.matrix(), map);
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (!std::ranges::equal(copy.codes(), packed.codes()) ||
            !std::ranges::equal(copy.scales(), packed.scales()) ||
            !std::ranges::equal(copy.outliers(), packed.outliers()))
            throw std::runtime_error("nondeterministic repack");
    }
    std::sort(pack_ms.begin(), pack_ms.end());

    std::array<double, 11> gemv_ms{};
    constexpr int repetitions = 5;
    ocs::split_gemv(packed, a, b, y);
    for (auto& ms : gemv_ms) {
        const auto start = Clock::now();
        for (int i = 0; i < repetitions; ++i) ocs::split_gemv(packed, a, b, y);
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repetitions;
    }
    std::sort(gemv_ms.begin(), gemv_ms.end());
    const double latency = gemv_ms[gemv_ms.size() / 2];
    std::vector<float> dense(rows * cols);
    ocs::unpack(packed, dense);
    return {pct, k, k ? packed.storage_bytes() : packed.payload_bytes(),
            pack_ms[pack_ms.size() / 2], latency, packed.payload_bytes() / (latency * 1e6),
            ocs::measure(data.w, dense), ocs::measure(data.reference, y)};
}

} // namespace

int main() {
    const Dataset data;
    const auto scores = ocs::score_channels(data.matrix());
    std::printf("N=%zu D=%zu seed=%u hot=%zu amplitude=20..50 kernel=%s FP16/Q4\n",
                rows, cols, seed, injected, ocs::avx2_available() ? "AVX2" : "scalar");
    std::vector<Result> results;
    for (double pct : {0.0, 0.5, 1.0, 1.5, 2.0}) {
        const auto map = ocs::select_channels(scores, {.top_pct = pct});
        if (pct == 1 && !std::ranges::equal(map.outlier_indices(), data.hot))
            throw std::runtime_error("did not recover all injected channels");
        results.push_back(benchmark(data, map, pct));
    }
    const auto& base = results.front();
    std::puts("pct K bytes extra_bytes overhead_pct repack_ms MB/s GEMV_ms GB/s");
    for (const auto& r : results) {
        const auto extra = r.bytes - base.bytes;
        std::printf("%.1f %zu %zu %zu %.4f %.3f %.2f %.4f %.3f\n", r.pct, r.count, r.bytes,
                    extra, 100.0 * extra / base.bytes, r.pack_ms,
                    data.matrix().data.size_bytes() / (r.pack_ms * 1e3), r.gemv_ms, r.gb_s);
    }
    std::puts("pct W_SQNR_dB W_lift_dB W_cos W_cos_delta y_SQNR_dB y_lift_dB y_cos y_cos_delta");
    for (const auto& r : results) {
        std::printf("%.1f %.6f %+.6f %.9f %+.9f %.6f %+.6f %.9f %+.9f\n", r.pct,
                    r.weights.sqnr_db, r.weights.sqnr_db - base.weights.sqnr_db,
                    r.weights.cosine, r.weights.cosine - base.weights.cosine,
                    r.output.sqnr_db, r.output.sqnr_db - base.output.sqnr_db,
                    r.output.cosine, r.output.cosine - base.output.cosine);
    }
}
