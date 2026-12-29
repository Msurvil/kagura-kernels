// SPDX-License-Identifier: MIT
#include <varint_bitpack_simd.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace vbs;
constexpr std::size_t count = 1u << 20;
constexpr std::size_t blocks = count / BitPack128::count;
using IDs = std::vector<std::int32_t>;
using Residuals = std::vector<std::uint32_t>;

void require(bool ok) {
    if (!ok) {
        std::cerr << "Benchmark correctness check failed\n";
        std::exit(1);
    }
}

template<class Run>
double throughput(Run run) {
    using Clock = std::chrono::steady_clock;
    run(); // Warm caches and dispatch.
    const auto measure = [&](unsigned iterations) {
        const auto start = Clock::now();
        for (unsigned i = 0; i < iterations; ++i) {
            run();
        }
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    unsigned repeats = 1;
    while (measure(repeats) < 0.01) {
        repeats *= 2;
    }
    std::array<double, 5> samples;
    for (auto& sample : samples) {
        sample = static_cast<double>(count) * repeats / measure(repeats) * 1e-9;
    }
    std::sort(samples.begin(), samples.end());
    return samples[2];
}

void report(std::string_view dataset, std::string_view method, std::size_t bytes,
            double pack, double unpack) {
    std::cout << std::left << std::setw(16) << dataset << std::setw(10) << method
              << std::right << std::fixed << std::setprecision(3)
              << std::setw(10) << pack << std::setw(10) << pack * 4
              << std::setw(10) << unpack << std::setw(10) << unpack * 4
              << std::setw(11) << bytes << std::setw(9)
              << (4.0 * count / static_cast<double>(bytes)) << "x\n";
}

void bench_raw(std::string_view name, const Residuals& input, Backend backend) {
    std::vector<std::uint8_t> bytes(count * 4 + blocks);
    Residuals decoded(count);
    std::size_t used = 0;
    const auto pack = [&] {
        auto dst = std::span{bytes};
        for (std::size_t i = 0; i < count; i += BitPack128::count) {
            unsigned width;
            const BitPack128::Input block(input.data() + i, BitPack128::count);
            require(BitPack128::pack(block, dst.subspan(1), width, backend));
            dst[0] = static_cast<std::uint8_t>(width);
            dst = dst.subspan(1 + BitPack128::packed_size(width));
        }
        used = bytes.size() - dst.size();
    };
    const auto unpack = [&] {
        auto src = std::span{bytes}.first(used);
        for (std::size_t i = 0; i < count; i += BitPack128::count) {
            const unsigned width = src[0];
            const BitPack128::Output block(decoded.data() + i, BitPack128::count);
            require(BitPack128::unpack(src.subspan(1), width, block, backend));
            src = src.subspan(1 + BitPack128::packed_size(width));
        }
        require(src.empty());
    };
    const auto p = throughput(pack);
    const auto u = throughput(unpack);
    require(decoded == input);
    report(name, backend == Backend::AVX2 ? "AVX2" : "Scalar", used, p, u);
}

void bench_codec(std::string_view name, const IDs& input) {
    std::vector<std::uint8_t> bytes(token_bound(count));
    IDs decoded(count);
    std::size_t used = 0;
    const auto p = throughput([&] {
        used = encode_tokens(input, bytes);
        require(used != 0);
    });
    const auto u = throughput([&] {
        require(decode_tokens(std::span{bytes}.first(used), decoded));
    });
    require(decoded == input);
    report(name, "Codec", used, p, u);
}

void run_dataset(std::string_view name, const IDs& ids, const Residuals& residuals) {
    bench_raw(name, residuals, Backend::Scalar);
    if (BitPack128::avx2_available()) {
        bench_raw(name, residuals, Backend::AVX2);
    }
    bench_codec(name, ids);
}

} // namespace

int main() {
    std::cout << "1048576 int32 values, median of 5, pack and unpack in G ints/s and GB/s (raw)\n"
                 "Scalar and AVX2 pack residuals plus width. Codec includes all transforms and headers.\n"
                 "Dataset         Method          Pack      GB/s    Unpack      GB/s      Bytes    Ratio\n";
    IDs ids(count);
    Residuals residuals(count);
    std::mt19937 rng(2026);
    for (std::size_t i = 0; i < count; ++i) {
        residuals[i] = static_cast<std::uint32_t>(rng() % 50257);
        ids[i] = static_cast<std::int32_t>(residuals[i]);
    }
    run_dataset("Token IDs", ids, residuals);

    std::int32_t page = 0;
    for (auto& id : ids) {
        page += static_cast<std::int32_t>(1 + rng() % 31);
        id = page;
    }
    require(delta_encode(ids, residuals, DeltaMode::Monotonic));
    run_dataset("Sorted pages", ids, residuals);

    std::int32_t value = 100000;
    for (auto& id : ids) {
        value += static_cast<std::int32_t>(rng() % 7) - 3;
        id = value;
    }
    require(delta_encode(ids, residuals, DeltaMode::ZigZag, 100000));
    run_dataset("Narrow deltas", ids, residuals);
}
