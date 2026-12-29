#include "wpk/pack.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {

using Byte = std::byte;
using Clock = std::chrono::steady_clock;
constexpr std::size_t rows = 2304;
constexpr std::size_t cols = 5120;
constexpr std::size_t lanes = 32;
constexpr std::size_t blocks = cols / lanes;
constexpr std::size_t bytes = lanes + 2;
constexpr std::size_t row_bytes = blocks * bytes;
constexpr std::size_t matrix_bytes = rows * row_bytes;
constexpr std::uint32_t tile_blocks = 16;
static_assert(cols % lanes == 0 && rows % 4 == 0 && blocks % tile_blocks == 0);
static_assert((2 * bytes * tile_blocks) % 64 == 0);

using Output = std::array<std::int32_t, rows>;
using Samples = std::vector<double>;

[[noreturn]] void fail(const char* reason) {
    std::fprintf(stderr, "%s\n", reason);
    std::exit(1);
}

void check(wpk::Status s) {
    if (s != wpk::Status::ok) fail("WPK1 operation failed");
}

struct Storage {
    std::vector<Byte> buffer;
    explicit Storage(std::size_t size) : buffer(size + 63) {}
    std::span<Byte> view() {
        const auto offset = (64 - reinterpret_cast<std::uintptr_t>(buffer.data()) % 64) % 64;
        return std::span{buffer}.subspan(offset, buffer.size() - 63);
    }
};

template<class T>
T load(const Byte* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

void generate(std::span<Byte> matrix, std::span<Byte> x) {
    std::mt19937 rng(42);
    for (Byte& v : x) v = static_cast<Byte>(rng() & 127u);
    for (std::size_t i = 0; i < matrix.size(); i += bytes) {
        for (std::size_t j = 0; j < lanes; ++j)
            matrix[i + j] = static_cast<Byte>(rng() & 255u);
        matrix[i + lanes] = static_cast<Byte>(1 + (rng() & 15u));
        matrix[i + lanes + 1] = Byte{};
    }
}

Output reference(const Byte* w, const Byte* x) {
    Output result{};
    for (auto& value : result) {
        std::int64_t sum = 0;
        for (std::size_t k = 0; k < blocks; ++k, w += bytes) {
            int dot = 0;
            for (std::size_t i = 0; i < lanes; ++i)
                dot += std::bit_cast<std::int8_t>(w[i]) * std::to_integer<int>(x[k * lanes + i]);
            sum += dot * load<std::int16_t>(w + lanes);
        }
        value = static_cast<std::int32_t>(sum);
    }
    return result;
}

int reduce(__m256i v) {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

// Each 34-byte block has 32 signed weights and a signed 16-bit integer scale.
// U7 activations keep pair sums in [-32512,32258]. The largest possible
// absolute full-row sum (5120 * 127 * 128 * 16) fits in a signed 32-bit lane.
template<std::size_t R, bool Packed>
void gemv(const Byte* weights, const Byte* x, Output& y) {
    constexpr auto step = Packed ? R * bytes : bytes;
    constexpr auto pitch = Packed ? bytes : row_bytes;
    for (std::size_t n = 0; n < rows; n += R) {
        __m256i sums[R]{};
        const auto* w = weights + n * row_bytes;
        for (std::size_t k = 0; k < blocks; ++k, w += step) {
            const auto a = load<__m256i>(x + k * lanes);
            for (std::size_t j = 0; j < R; ++j) {
                const auto* p = w + j * pitch;
                const auto pairs = _mm256_maddubs_epi16(a, load<__m256i>(p));
                const auto scale = _mm256_set1_epi16(load<std::int16_t>(p + lanes));
                sums[j] = _mm256_add_epi32(sums[j], _mm256_madd_epi16(pairs, scale));
            }
        }
        for (std::size_t j = 0; j < R; ++j) y[n + j] = reduce(sums[j]);
    }
}

template<class F>
double elapsed_us(F f) {
    const auto begin = Clock::now();
    f();
    const auto end = Clock::now();
    return std::chrono::duration<double, std::micro>(end - begin).count();
}

double median(Samples values) {
    std::sort(values.begin(), values.end());
    const auto mid = values.size() / 2;
    return (values[mid] + values[(values.size() - 1) / 2]) * 0.5;
}

void throughput(std::span<const Byte> raw, std::span<Byte> packed, std::uint32_t r) {
    const wpk::Shape shape{rows, blocks, bytes, r, tile_blocks};
    wpk::Layout l{};
    check(wpk::describe(shape, l));
    if (l.payload_bytes != raw.size()) fail("Benchmark requires a gap-free tile stride");
    Storage scratch(raw.size());
    auto decoded = scratch.view();
    Samples forward, inverse;
    check(wpk::pack(shape, raw, packed));
    check(wpk::unpack(packed, decoded));
    for (int i = 0; i < 15; ++i) {
        forward.push_back(elapsed_us([&] { check(wpk::pack(shape, raw, packed)); }));
        inverse.push_back(elapsed_us([&] { check(wpk::unpack(packed, decoded)); }));
    }
    if (!std::equal(raw.begin(), raw.end(), decoded.begin())) fail("Round trip failed");
    const auto kb = static_cast<double>(raw.size()) / 1000;
    std::printf("R=%u  pack %.3f GB/s  unpack %.3f GB/s\n", r, kb / median(forward), kb / median(inverse));
}

void evict(std::span<const Byte> weights) {
    for (std::size_t i = 0; i < weights.size(); i += 64) _mm_clflush(weights.data() + i);
    _mm_mfence();
    _mm_lfence();
}

struct Case {
    const char* label;
    std::span<const Byte> weights;
    void (*run)(const Byte*, const Byte*, Output&);
    Samples times{};
};

void compare(std::span<const Byte> raw, std::span<const Byte> p2, std::span<const Byte> p4,
             const Byte* x, int trials) {
    const auto expected = reference(raw.data(), x);
    Output y{};
    std::array cases{
        Case{"row-major R=1", raw, gemv<1, false>},
        Case{"row-major R=2", raw, gemv<2, false>},
        Case{"row-major R=4", raw, gemv<4, false>},
        Case{"packed    R=2", p2, gemv<2, true>},
        Case{"packed    R=4", p4, gemv<4, true>}
    };
    std::array<std::size_t, 5> order{};
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(67);
    for (int i = -1; i < trials; ++i) {
        std::shuffle(order.begin(), order.end(), rng);
        for (auto id : order) {
            auto& c = cases[id];
            y.fill(std::numeric_limits<std::int32_t>::min());
            evict(c.weights);
            const auto us = elapsed_us([&] { c.run(c.weights.data(), x, y); });
            if (y != expected) fail("GEMV mismatch");
            if (i >= 0) c.times.push_back(us);
        }
    }
    std::printf("Cold weights (CLFLUSH), %d trials, scalar parity passed\n", trials);
    const auto baseline = median(cases[0].times);
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto& c = cases[i];
        const auto us = median(c.times);
        auto ordered = c.times;
        std::sort(ordered.begin(), ordered.end());
        const auto last = ordered.size() - 1;
        std::printf("%s  %8.2f us  [p25 %.2f, p75 %.2f]  %.3fx vs R=1",
                    c.label, us, ordered[last / 4], ordered[3 * last / 4], baseline / us);
        if (i >= 3) {
            const auto& paired = cases[i - 2].times;
            int wins = 0;
            for (int t = 0; t < trials; ++t) wins += c.times[t] < paired[t];
            std::printf("  %.3fx vs matched row-major (%d/%d faster)", median(paired) / us, wins, trials);
        }
        std::putchar('\n');
    }
}

} // namespace

int main(int argc, char** argv) {
    int trials = 31;
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        const auto* end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, trials);
        if (argc != 2 || parsed.ec != std::errc{} || parsed.ptr != end || trials < 1 || trials > 10001)
            fail("Usage: weight_pack_bench [trials from 1 to 10001]");
    }
    std::printf("N=%zu K=%zu  %zu bytes, %zu blocks/row, tile=%u  pack backend=%s\n",
                rows, cols, matrix_bytes, blocks, tile_blocks, wpk::avx2_available() ? "AVX2" : "portable");
    Storage raw(matrix_bytes), p2(matrix_bytes + 64), p4(matrix_bytes + 64);
    alignas(64) std::array<Byte, cols> x{};
    generate(raw.view(), x);
    throughput(raw.view(), p2.view(), 2);
    throughput(raw.view(), p4.view(), 4);
    compare(raw.view(), p2.view().subspan(64), p4.view().subspan(64), x.data(), trials);
}
