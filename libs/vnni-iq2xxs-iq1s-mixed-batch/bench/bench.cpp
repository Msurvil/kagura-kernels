#include <vnni_iq/dispatcher.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {
using namespace vnni_iq;
constexpr std::size_t experts = 32;
constexpr std::size_t rows = 4608;
constexpr std::size_t blocks = 32;
constexpr std::size_t mib = 1024 * 1024;
constexpr auto target_bytes = experts / 2 * rows * blocks *
    (block_bytes(Format::iq2_xxs) + block_bytes(Format::iq1_s));
static_assert(target_bytes >= 256 * mib);

std::size_t positive(std::string_view s) {
    std::size_t n = 0;
    const auto end = s.data() + s.size();
    const auto parsed = std::from_chars(s.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !n)
        throw std::invalid_argument("expected a positive integer");
    return n;
}

const char* name(Backend b) {
    switch (b) {
    case Backend::avx2: return "avx2";
    case Backend::avx_vnni: return "vnni";
    case Backend::scalar: return "scalar";
    default: return "auto";
    }
}

Backend parse(std::string_view s) {
    for (auto b : {Backend::automatic, Backend::scalar, Backend::avx2, Backend::avx_vnni})
        if (s == name(b)) return b;
    throw std::invalid_argument("unknown backend");
}

std::size_t flush_line_size() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 1);
    const unsigned b = static_cast<unsigned>(regs[1]);
    const unsigned d = static_cast<unsigned>(regs[3]);
#else
    unsigned a, b, c, d;
    __cpuid(1, a, b, c, d);
#endif
    if (d & (1u << 19)) return ((b >> 8) & 255u) * 8;
#endif
    return 0;
}

struct ColdWeights {
    const std::size_t line = flush_line_size();
    std::vector<unsigned char> eviction =
        std::vector<unsigned char>(line ? 0 : 256 * mib, 1);

    void evict(std::span<const Expert> batch) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (line) {
            for (const auto& e : batch) {
                for (std::size_t i = 0; i < e.weights.size(); i += line)
                    _mm_clflush(e.weights.data() + i);
                _mm_clflush(&e.weights.back()); // final partial line on unaligned allocations
            }
            _mm_mfence();
            return;
        }
#else
        (void)batch;
#endif
        const volatile unsigned char* bytes = eviction.data();
        for (std::size_t i = 0; i < eviction.size(); i += 64) (void)bytes[i];
    }
};

struct Input {
    std::array<Q8K, blocks> x{};
    std::array<std::vector<std::byte>, experts> weights;
    std::array<std::vector<float>, experts> out;
    std::array<Expert, experts> batch{};

    Input() {
        std::mt19937 rng(147);
        for (auto& a : x) {
            a.d = -0.007f;
            for (unsigned i = 0; i < 256; ++i) {
                a.qs[i] = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
                a.bsums[i / 16] += a.qs[i];
            }
        }
        std::size_t total = 0;
        for (std::size_t i = 0; i < experts; ++i) {
            const auto format = i % 2 ? Format::iq1_s : Format::iq2_xxs;
            const auto bytes = block_bytes(format);
            auto& w = weights[i];
            w.resize(rows * blocks * bytes);
            total += w.size();
            for (auto& v : w) v = static_cast<std::byte>(rng() & 255);
            for (std::size_t p = 0; p < w.size(); p += bytes)
                w[p + 1] = static_cast<std::byte>(0x20 | (rng() & 15)); // finite FP16
            out[i].resize(rows);
            batch[(13 * i + 7) % experts] = {format, w, out[i]};
        }
        if (total != target_bytes) throw std::logic_error("wrong working set");
    }

    double checksum() const {
        double sum = 0;
        for (const auto& e : batch)
            for (auto v : e.output) sum += v;
        return sum;
    }
};

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 4) throw std::invalid_argument("too many arguments");
        const auto threads = argc > 1 ? positive(argv[1]) : std::max(1u, std::thread::hardware_concurrency());
        const auto samples = argc > 2 ? positive(argv[2]) : 7;
        const auto backend = argc > 3 ? parse(argv[3]) : Backend::automatic;
        Dispatcher pool(threads, 16, backend);
        Input data;
        ColdWeights cold;
        std::vector<double> times(samples);
        if (pool.run(data.batch, data.x) != Status::ok) throw std::runtime_error("warmup failed");
        const double expected = data.checksum();
        std::cout << "mixed " << experts << " experts, " << rows << " rows each, K="
                  << blocks * block_size << ", " << target_bytes / mib << " MiB, "
                  << threads << " threads, " << name(pool.backend()) << ", "
                  << (cold.line ? "CLFLUSH" : "eviction sweep") << ", " << samples << " samples\n";
        for (auto& seconds : times) {
            for (auto& e : data.batch)
                std::fill(e.output.begin(), e.output.end(), std::numeric_limits<float>::quiet_NaN());
            cold.evict(data.batch);
            const auto start = std::chrono::steady_clock::now();
            const auto status = pool.run(data.batch, data.x);
            const auto end = std::chrono::steady_clock::now();
            seconds = std::chrono::duration<double>(end - start).count();
            if (status != Status::ok || !std::isfinite(expected) || data.checksum() != expected)
                throw std::runtime_error("output verification failed");
        }
        std::sort(times.begin(), times.end());
        const double median = 0.5 * (times[(samples - 1) / 2] + times[samples / 2]);
        std::cout << std::fixed << std::setprecision(3) << "median " << median * 1e3
                  << " ms, " << target_bytes / median / 1e9 << " GB/s, checksum " << expected << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\nusage: iq_bench [threads [samples [auto|avx2|vnni|scalar]]]\n";
        return 1;
    }
}
