#include "test_support.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using test::copiers;
using test::require;
constexpr std::size_t line = ddr5::preferred_alignment;
constexpr std::size_t mib = 1024 * 1024;

void dispatch() {
#if !defined(DDR5_TEST_AVX2)
    require(!ddr5::avx2_available(), "disabled build selected AVX2");
#elif defined(_MSC_VER)
    // The feature check is process-wide and must remain stable.
    const bool initial = ddr5::avx2_available();
    require(ddr5::avx2_available() == initial, "inconsistent dispatch");
#else
    require(ddr5::avx2_available() == (__builtin_cpu_supports("avx2") != 0),
            "unexpected SIMD availability");
#endif
    std::cout << "AVX2 kernels available: " << ddr5::avx2_available() << '\n';
}

void contract() {
    alignas(line) std::array<std::byte, 257> data{};
    data[31] = std::byte{0xab};
    const auto original = data;
    for (auto [name, copy] : copiers) {
        require(copy(nullptr, nullptr, 0) == nullptr, name);
        require(copy(nullptr, data.data(), 0) == nullptr, name);
        require(copy(data.data(), nullptr, 0) == data.data(), name);
        require(copy(data.data(), data.data(), data.size()) == data.data(), name);
        require(data == original, "identity copy modified bytes");
    }
}

// Keep one aligned base per buffer so offsets are actual residues modulo 64.
std::byte* aligned(std::vector<std::byte>& bytes) {
    void* p = bytes.data();
    auto space = bytes.size();
    return static_cast<std::byte*>(std::align(line, space - line, p, space));
}

class Fixture {
public:
    explicit Fixture(std::size_t capacity)
        : source_(capacity + 4 * line), output_(source_.size()), expected_(source_.size()) {
        std::mt19937 rng(173);
        for (auto& b : source_) {
            b = static_cast<std::byte>(rng() & 255u);
        }
    }

    void check(std::size_t bytes, std::size_t src_offset, std::size_t dst_offset) {
        auto* src = aligned(source_) + line + src_offset;
        auto* dst = aligned(output_) + line + dst_offset;
        auto* ref = expected_.data() + line;
        const auto extent = bytes + 2 * line;
        std::memset(ref - line, 0xa5, extent);
        std::memcpy(ref, src, bytes);
        for (auto [name, copy] : copiers) {
            std::memset(dst - line, 0xa5, extent);
            if (copy(dst, src, bytes) != dst ||
                std::memcmp(dst - line, ref - line, extent) != 0 ||
                std::memcmp(src, ref, bytes) != 0) {
                std::cerr << name << " bytes=" << bytes << " src+" << src_offset
                          << " dst+" << dst_offset << '\n';
                throw std::runtime_error("return value, payload, guard or source mismatch");
            }
        }
    }

private:
    std::vector<std::byte> source_, output_, expected_;
};

void boundaries() {
    Fixture data(8193);
    for (std::size_t n = 0; n <= 1025; ++n) {
        data.check(n, 0, 0);
        data.check(n, 31, 1);
        data.check(n, 1, 63);
    }
    constexpr std::size_t page_edges[] = {4095, 4096, 4097, 8191, 8192, 8193};
    for (auto n : page_edges) {
        data.check(n, 0, 0);
        data.check(n, 42, 23);
    }
}

void alignment_matrix() {
    // At most 63 head bytes, one full 256-byte iteration and every possible
    // remainder. Include the transition into the second iteration as well.
    constexpr std::size_t limit = 9 * line - 1;
    Fixture data(limit);
    for (std::size_t src = 0; src < line; ++src) {
        for (std::size_t dst = 0; dst < line; ++dst) {
            for (std::size_t n = 0; n <= limit; ++n) {
                data.check(n, src, dst);
            }
        }
    }
}

void adjacent_ranges() {
    alignas(line) std::array<std::byte, 2048> bytes{};
    for (std::size_t n = 1; n <= 900; ++n) {
        for (auto [name, copy] : copiers) {
            for (std::size_t i = 0; i < n; ++i) {
                bytes[i] = static_cast<std::byte>(i & 255u);
            }
            auto* a = bytes.data();
            auto* b = a + n;
            std::memset(b, 0, n);
            copy(b, a, n);
            require(std::memcmp(a, b, n) == 0, name);
            std::memset(a, 0xff, n);
            copy(a, b, n);
            require(std::memcmp(a, b, n) == 0, name);
        }
    }
}

void bit_patterns() {
    constexpr auto payload_nan = std::bit_cast<float>(std::uint32_t{0x7fc12345});
    constexpr auto subnormal = std::bit_cast<float>(std::uint32_t{1});
    alignas(line) constexpr std::array<float, 64> weights{
        -0.0f, 0.0f, subnormal, 1.0f, -8.25f, payload_nan
    };
    alignas(line) std::array<float, weights.size()> out{};
    for (auto [name, copy] : copiers) {
        out.fill(1.0f);
        copy(out.data(), weights.data(), sizeof(weights));
        require(std::memcmp(out.data(), weights.data(), sizeof(weights)) == 0, name);
    }
}

void random_sizes() {
    constexpr std::size_t limit = 128 * 1024;
    Fixture data(limit);
    std::mt19937 rng(421);
    for (int i = 0; i < 1024; ++i) {
        const auto n = rng() % (limit + 1);
        const auto src = rng() % line;
        const auto dst = rng() % line;
        data.check(n, src, dst);
    }
}

void expert_blobs() {
    Fixture data(10 * mib + 63);
    for (std::size_t size = 7; size <= 10; ++size) {
        data.check(size * mib, 0, 0);
        data.check(size * mib - 1, 3, 57);
        data.check(size * mib + 37, 63, 1);
    }
}

void publication() {
    // The caller still needs release/acquire to hand a copied blob to a reader.
    alignas(line) std::array<std::byte, 65536 + 17> src{}, dst{};
    std::atomic<bool> ready{false};
    bool valid = true;
    constexpr int rounds = 64;
    std::thread reader([&] {
        for (int i = 0; i < rounds; ++i) {
            while (!ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            valid = std::memcmp(dst.data(), src.data(), src.size()) == 0 && valid;
            ready.store(false, std::memory_order_release);
        }
    });
    for (int i = 0; i < rounds; ++i) {
        while (ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        src.fill(static_cast<std::byte>(i + 1));
        ddr5::copy_nt(dst.data(), src.data(), src.size());
        ready.store(true, std::memory_order_release);
    }
    reader.join();
    require(valid, "reader observed incomplete promotion");
}

} // namespace

int main(int argc, char** argv) {
    const struct {
        std::string_view name;
        void (*run)();
    } cases[] = {
        {"dispatch", dispatch}, {"contract", contract}, {"boundaries", boundaries},
        {"alignment_matrix", alignment_matrix}, {"adjacent_ranges", adjacent_ranges},
        {"bit_patterns", bit_patterns}, {"random_sizes", random_sizes},
        {"expert_blobs", expert_blobs}, {"guard_pages", test::guard_pages},
        {"publication", publication},
    };
    try {
        for (auto [name, run] : cases) {
            if (argc == 2 && name == argv[1]) {
                run();
                return 0;
            }
        }
        std::cerr << "Expected a registered test name\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
