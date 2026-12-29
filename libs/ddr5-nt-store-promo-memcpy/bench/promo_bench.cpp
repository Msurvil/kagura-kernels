#include <ddr5/promo_memcpy.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kib = 1024;
constexpr std::size_t mib = 1024 * kib;
constexpr std::size_t line = ddr5::preferred_alignment;
constexpr std::size_t slots = 8;
constexpr std::size_t stride = 10 * mib;
constexpr std::size_t bandwidth_trials = 15;
constexpr std::size_t probe_trials = 45;
constexpr std::array methods{ddr5::copy_nt, ddr5::copy_regular, ddr5::copy_memcpy};

template<std::size_t N>
double median(std::array<double, N> samples) {
    static_assert(N % 2 == 1);
    auto middle = samples.begin() + N / 2;
    std::nth_element(samples.begin(), middle, samples.end());
    return *middle;
}

class Buffers {
public:
    Buffers() : storage_(2 * slots * stride + line) {
        void* p = storage_.data();
        auto space = storage_.size();
        src_ = static_cast<std::byte*>(std::align(line, 2 * slots * stride, p, space));
        dst_ = src_ + slots * stride;
        std::mt19937_64 rng(123);
        for (std::size_t i = 0; i < slots * stride; i += sizeof(std::uint64_t)) {
            const std::uint64_t value = rng();
            std::memcpy(src_ + i, &value, sizeof(value));
        }
    }

    void copy(std::size_t method, std::size_t slot, std::size_t bytes) {
        methods[method](dst_ + slot * stride, src_ + slot * stride, bytes);
    }

    void warm_up() {
        for (std::size_t m = 0; m < methods.size(); ++m) {
            std::memset(dst_, 0, slots * stride);
            for (std::size_t s = 0; s < slots; ++s) {
                copy(m, s, stride);
            }
            if (std::memcmp(src_, dst_, slots * stride) != 0) {
                throw std::runtime_error("copy verification failed");
            }
        }
    }

private:
    std::vector<std::byte> storage_;
    std::byte* src_;
    std::byte* dst_;
};

void bandwidth(Buffers& buffers, std::size_t bytes) {
    std::array<std::array<double, bandwidth_trials>, methods.size()> rates{};
    for (std::size_t trial = 0; trial < bandwidth_trials; ++trial) {
        for (std::size_t i = 0; i < methods.size(); ++i) {
            const auto m = (i + trial) % methods.size();
            const auto start = Clock::now();
            for (std::size_t s = 0; s < slots; ++s) {
                buffers.copy(m, s, bytes);
            }
            const std::chrono::duration<double> elapsed = Clock::now() - start;
            rates[m][trial] = static_cast<double>(bytes * slots) / (1024 * mib) / elapsed.count();
        }
    }
    std::printf("%9zu", bytes / mib);
    for (const auto& samples : rates) {
        std::printf(" %10.2f", median(samples));
    }
    std::puts("");
}

class Probe {
    struct alignas(line) Node {
        Node* volatile next;
    };
    static_assert(sizeof(Node) == line);

public:
    explicit Probe(std::size_t bytes) : nodes_(bytes / line) {
        std::vector<std::size_t> order(nodes_.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::shuffle(order.begin(), order.end(), std::mt19937(42));
        auto prev = order.back();
        for (auto index : order) {
            nodes_[prev].next = &nodes_[index];
            prev = index;
        }
    }

    // Each volatile load produces the address of the next, unrelated line.
    // Time only one lap after a copy so later, warm laps can't hide eviction.
    void lap() const {
        const Node* current = nodes_.data();
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            current = current->next;
        }
    }

    double latency() const {
        const auto start = Clock::now();
        lap();
        const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
        return elapsed.count() / static_cast<double>(nodes_.size());
    }

private:
    std::vector<Node> nodes_;
};

void retention(Buffers& buffers, const Probe& probe, std::size_t bytes) {
    std::array<double, probe_trials * methods.size()> warm{};
    std::array<std::array<double, probe_trials>, methods.size()> after{};
    for (std::size_t trial = 0; trial < probe_trials; ++trial) {
        for (std::size_t i = 0; i < methods.size(); ++i) {
            const auto m = (i + trial) % methods.size();
            const auto sample = trial * methods.size() + i;
            probe.lap();
            probe.lap();
            warm[sample] = probe.latency();
            buffers.copy(m, sample % slots, bytes);
            after[m][trial] = probe.latency();
        }
    }
    std::printf("%9zu %10.2f", bytes / kib, median(warm));
    for (const auto& samples : after) {
        std::printf(" %10.2f", median(samples));
    }
    std::puts("");
}

} // namespace

int main(int argc, char** argv) {
    std::size_t probe_kib = 256;
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        const auto end = arg.data() + arg.size();
        const auto result = std::from_chars(arg.data(), end, probe_kib);
        if (argc != 2 || result.ec != std::errc{} || result.ptr != end ||
            probe_kib < 16 || probe_kib > 4096) {
            std::fprintf(stderr, "Usage: promo_bench [probe-KiB (16..4096)]\n");
            return 1;
        }
    }

    try {
        std::puts(ddr5::avx2_available() ? "AVX2 kernels enabled" :
                  "AVX2 unavailable: NT and regular both fall back to std::memcpy");
        Buffers buffers;
        buffers.warm_up();
        std::printf("Payload GiB/s (median of %zu sweeps of %zu slots)\n", bandwidth_trials, slots);
        std::puts(" copy MiB         NT    regular     memcpy");
        for (std::size_t size = 7; size <= 10; ++size) {
            bandwidth(buffers, size * mib);
        }

        Probe probe(probe_kib * kib);
        std::printf("\n%zu KiB retention probe, ns/load (median of %zu trials per method)\n",
                    probe_kib, probe_trials);
        std::puts(" copy KiB       warm         NT    regular     memcpy");
        retention(buffers, probe, 192 * kib);
        for (std::size_t size = 7; size <= 10; ++size) {
            retention(buffers, probe, size * mib);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
