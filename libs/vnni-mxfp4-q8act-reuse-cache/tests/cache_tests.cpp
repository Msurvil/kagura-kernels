// SPDX-License-Identifier: MIT
#include <mxfp4/q8_cache.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using namespace mxfp4;
using Floats = std::vector<float>;
using Blocks = std::vector<BlockQ8_32>;
using Weights = std::vector<BlockMXFP4>;

[[noreturn]] void fail(const char* expr, int line) {
    std::fprintf(stderr, "line %d failed: %s\n", line, expr);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

constexpr Backend implementations[]{Backend::scalar, Backend::avx2, Backend::avx_vnni};
constexpr auto huge = std::numeric_limits<std::size_t>::max();
constexpr float largest = std::numeric_limits<float>::max();
constexpr float tiny = std::numeric_limits<float>::denorm_min();
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();
static_assert(std::is_trivially_copyable_v<Q8Cache>);
static_assert(std::is_same_v<decltype(Q8Cache{}.token(0)), std::span<const BlockQ8_32>>);
static_assert(std::is_same_v<decltype(Q8Cache{}.blocks()), std::span<const BlockQ8_32>>);

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void compare(const BlockQ8_32& x, const BlockQ8_32& y) {
    CHECK(same(x.scale, y.scale));
    CHECK(x.qs == y.qs);
    CHECK(x.sum == y.sum);
}

// Independent reference: manually break ties on the magnitude, then restore sign.
BlockQ8_32 reference(std::span<const float> row) {
    BlockQ8_32 out{};
    float peak = 0.0f;
    for (const float v : row)
        if (std::isfinite(v)) peak = std::max(peak, std::fabs(v));
    if (peak == 0) return out;
    out.scale = std::max(tiny, peak / 127.0f);
    for (std::size_t i = 0; i < row.size(); ++i) {
        if (!std::isfinite(row[i])) continue;
        const float v = std::abs(row[i]) / out.scale;
        int q = static_cast<int>(v);
        const float fraction = v - static_cast<float>(q);
        if (fraction > 0.5f || (fraction == 0.5f && q % 2)) ++q;
        q = std::min(q, 127);
        if (row[i] < 0) q = -q;
        out.sum += q;
        out.qs[i] = static_cast<std::int8_t>(q);
    }
    return out;
}

void check_quant(std::span<const float> input, std::size_t tokens, std::size_t width,
                 std::size_t stride) {
    const auto pitch = (width + 31) / 32;
    Blocks ref;
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t i = 0; i < width; i += 32) {
            const auto n = std::min<std::size_t>(32, width - i);
            ref.push_back(reference(input.subspan(t * stride + i, n)));
        }
    }
    for (const auto backend : implementations) {
        if (!available(backend)) continue;
        BlockQ8_32 guard{42.5f, -123, {}};
        guard.qs.fill(66);
        Blocks storage(ref.size() + 2, guard);
        const auto cache = quantize_once(input, tokens, width, std::span(storage).subspan(1),
                                         backend, stride);
        CHECK(cache && cache.backend() == backend);
        CHECK(cache.tokens() == tokens && cache.width() == width);
        CHECK(cache.blocks_per_token() == pitch);
        CHECK(cache.blocks().size() == ref.size());
        CHECK(cache.blocks().data() == storage.data() + 1);
        CHECK(cache.token(tokens).empty() && cache.token(huge).empty());
        for (std::size_t t = 0; t < tokens; ++t) {
            const auto row = cache.token(t);
            CHECK(row.size() == pitch && row.data() == storage.data() + 1 + pitch * t);
            for (std::size_t i = 0; i < pitch; ++i) compare(row[i], ref[t * pitch + i]);
        }
        compare(guard, storage.front());
        compare(guard, storage.back());
    }
}

const char* selected() {
    if (best_backend() == Backend::avx_vnni) return "avx-vnni";
    if (best_backend() == Backend::avx2) return "avx2";
    return "scalar";
}

void dispatch() {
    std::printf("Selected backend: %s\n", selected());
    CHECK(available(Backend::automatic) && available(Backend::scalar));
    CHECK(!available(static_cast<Backend>(99)));
    CHECK(!available(Backend::avx_vnni) || available(Backend::avx2));
    std::array<float, 32> input{127};
    std::array<BlockQ8_32, 1> storage{};
    Backend best = Backend::scalar;
    for (const auto backend : implementations) {
        const auto cache = quantize_once(input, 1, 32, storage, backend);
        CHECK(static_cast<bool>(cache) == available(backend));
        if (cache) {
            CHECK(cache.backend() == backend);
            best = backend;
        }
    }
    const auto cache = quantize_once(input, 1, 32, storage);
    CHECK(best == best_backend() && cache.backend() == best);
}

void validation() {
    CHECK(required_blocks(0, 1) == 0 && required_blocks(9, 1) == 0);
    CHECK(required_blocks(1, 0) == 0 && required_blocks(huge, huge) == 0);
    CHECK(required_blocks(1, huge) == 0 && required_blocks(8, huge / 8) == 0);
    CHECK(required_blocks(1, 1) == 1 && required_blocks(8, 64) == 16);
    CHECK(required_blocks(8, 65) == 24);

    Floats input(66, 3.0f);
    Blocks storage(4, BlockQ8_32{1.0f, 11, {}});
    const auto original = storage;
    CHECK(!quantize_once({}, 1, 1, storage));
    CHECK(!quantize_once(input, 0, 32, storage));
    CHECK(!quantize_once(input, 9, 1, storage));
    CHECK(!quantize_once(input, 1, 0, storage));
    CHECK(!quantize_once(input, 1, 67, storage));
    CHECK(!quantize_once(input, 2, 33, {}));
    CHECK(!quantize_once(input, 2, 33, std::span(storage).first(3)));
    CHECK(!quantize_once(input, 2, 33, storage, Backend::automatic, 32));
    CHECK(!quantize_once(input, 2, 33, storage, Backend::automatic, 34));
    CHECK(!quantize_once(input, 2, 33, storage, Backend::automatic, huge));
    CHECK(!quantize_once(input, 1, 1, storage, static_cast<Backend>(99)));
    for (auto backend : implementations)
        if (!available(backend)) CHECK(!quantize_once(input, 2, 33, storage, backend));
    CHECK(std::memcmp(storage.data(), original.data(), storage.size() * sizeof(BlockQ8_32)) == 0);

    const auto cache = quantize_once(input, 2, 33, storage);
    CHECK(cache);
    Weights weights(6, BlockMXFP4{127, {}});
    Floats result(7, 19.0f);
    CHECK(!Q8Cache{}.apply_expert(weights, 3, result));
    CHECK(!cache.apply_expert(weights, 0, result));
    CHECK(!cache.apply_expert(weights, huge, result));
    CHECK(!cache.apply_expert(std::span(weights).first(5), 3, result));
    CHECK(!cache.apply_expert(weights, 3, std::span(result).first(5)));
    CHECK(result == Floats(7, 19.0f));
    CHECK(cache.apply_expert(weights, 3, result));
    CHECK(result[0] == 0.0f && result[5] == 0.0f && result[6] == 19.0f);
}

void rounding() {
    // Exact unit scale, both signs, and every representable half-integer tie.
    for (int q = -127; q <= 126; ++q) {
        const float tie = static_cast<float>(q) + 0.5f;
        const std::array<float, 5> input{127, -127, tie, std::nextafter(tie, -inf),
                                         std::nextafter(tie, inf)};
        check_quant(input, 1, input.size(), input.size());
    }
    for (float v : {-127.0f, 127.0f, 0.0f, -0.0f}) check_quant(Floats(32, v), 1, 32, 32);
}

void extremes() {
    const std::array<float, 9> values{tiny, -tiny, 190 * tiny, -190 * tiny, largest, -largest,
                                      inf, -inf, nan_value};
    for (float v : values) check_quant(Floats(32, v), 1, 32, 32);
    for (std::size_t pos = 0; pos < 32; ++pos) {
        Floats input(32, 1.0f);
        input[pos] = values[pos % values.size()];
        input[(pos + 3) % 32] = std::bit_cast<float>(0x7f800001u);
        input[(pos + 9) % 32] = -inf;
        check_quant(input, 1, 32, 32);
    }
    for (int i = 1; i <= 512; ++i) {
        const float v = static_cast<float>(i) * tiny;
        const std::array<float, 5> subnormals{v, -v, v / 2, -v / 2, tiny};
        check_quant(subnormals, 1, 5, 5);
    }
}

void tails() {
    for (std::size_t m = 1; m <= 8; ++m) {
        for (std::size_t width = 1; width <= 97; ++width) {
            const auto stride = width + 7;
            // Unaligned start, sentinel gaps, no readable padding on the final row.
            Floats input(1 + (m - 1) * stride + width, largest);
            for (std::size_t t = 0; t < m; ++t)
                for (std::size_t i = 0; i < width; ++i)
                    input[1 + t * stride + i] = static_cast<float>((t + 1) * (i + 1));
            check_quant(std::span(input).subspan(1), m, width, stride);
        }
    }
}

Floats make_input(std::size_t count, std::mt19937& rng) {
    Floats values(count);
    for (auto& x : values)
        x = static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 997.0f;
    return values;
}

Weights make_weights(std::size_t count, std::mt19937& rng) {
    Weights weights(count);
    for (auto& w : weights) {
        w.e8m0 = static_cast<std::uint8_t>(119 + rng() % 13);
        for (auto& byte : w.qs) byte = static_cast<std::uint8_t>(rng());
    }
    return weights;
}

void quant_parity() {
    std::mt19937 rng(1425);
    for (std::size_t m = 1; m <= 8; ++m) {
        for (std::size_t width : {32, 129, 1024, 4091, 4096}) {
            auto input = make_input(m * width, rng);
            check_quant(input, m, width, width);
            for (auto& x : input) x = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
            check_quant(input, m, width, width);
        }
    }
}

float decoded(std::uint8_t nibble) {
    constexpr float magnitude[]{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (nibble & 8 ? -1.0f : 1.0f) * magnitude[nibble & 7];
}

float reference_dot(std::span<const BlockQ8_32> row, const BlockMXFP4* weights) {
    float total = 0;
    for (std::size_t b = 0; b < row.size(); ++b) {
        double dot = 0;
        for (std::size_t i = 0; i < 32; ++i) {
            const auto byte = weights[b].qs[i % 16];
            const auto code = static_cast<std::uint8_t>(i < 16 ? byte & 15 : byte >> 4);
            dot += decoded(code) * row[b].qs[i];
        }
        total += static_cast<float>(std::ldexp(dot * row[b].scale, weights[b].e8m0 - 127));
    }
    return total;
}

void codebook() {
    Weights weights(256);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i].e8m0 = 127;
        weights[i].qs.fill(static_cast<std::uint8_t>(i));
    }
    for (auto backend : implementations) {
        if (!available(backend)) continue;
        Blocks storage(1);
        Floats output(weights.size());
        for (std::size_t lane = 0; lane < 32; ++lane) {
            Floats input(32, 0.0f);
            input[lane] = 127;
            const auto cache = quantize_once(input, 1, 32, storage, backend);
            CHECK(cache.apply_expert(weights, weights.size(), output));
            for (std::size_t i = 0; i < weights.size(); ++i) {
                const auto code = static_cast<std::uint8_t>(lane < 16 ? i & 15 : i >> 4);
                CHECK(output[i] == 127 * decoded(code));
            }
        }
        Weights exponents(256);
        for (std::size_t i = 0; i < exponents.size(); ++i) {
            exponents[i].e8m0 = static_cast<std::uint8_t>(i);
            exponents[i].qs[0] = 2;
        }
        const std::array<float, 2> input{1, 127};
        const auto cache = quantize_once(input, 1, 2, storage, backend);
        CHECK(cache.apply_expert(exponents, exponents.size(), output));
        for (int e = 0; e < 255; ++e) CHECK(same(output[e], std::ldexp(1.0f, e - 127)));
        CHECK(std::isnan(output[255]));

        // Stress the bias correction and the most positive/negative pair sums.
        for (float x : {-127.0f, 127.0f}) {
            const auto uniform = quantize_once(Floats(32, x), 1, 32, storage, backend);
            CHECK(uniform.apply_expert(weights, weights.size(), output));
            CHECK(output[0x77] == x * 32 * 6 && output[0xff] == -x * 32 * 6);
            CHECK(output[0x88] == 0 && output[0x00] == 0);
        }
    }
}

void dot_parity() {
    std::mt19937 rng(2026);
    constexpr std::size_t rows = 17;
    for (std::size_t m = 1; m <= 8; ++m) {
        for (std::size_t width : {1, 17, 32, 63, 128, 255, 2048, 4101}) {
            const auto input = make_input(m * width, rng);
            Blocks storage(required_blocks(m, width));
            const auto pitch = storage.size() / m;
            const auto weights = make_weights(rows * pitch, rng);
            Floats output(m * rows);
            for (auto backend : implementations) {
                if (!available(backend)) continue;
                const auto cache = quantize_once(input, m, width, storage, backend);
                CHECK(cache.apply_expert(weights, rows, output));
                for (std::size_t t = 0; t < m; ++t) {
                    for (std::size_t r = 0; r < rows; ++r) {
                        const float ref = reference_dot(cache.token(t), weights.data() + r * pitch);
                        CHECK(same(output[t * rows + r], ref));
                    }
                }
            }
        }
    }
}

void reuse() {
    constexpr std::size_t width = 729, rows = 13, experts = 6;
    std::mt19937 rng(42);
    for (std::size_t m = 1; m <= 8; ++m) {
        const auto original = make_input(m * width, rng);
        for (auto backend : implementations) {
            if (!available(backend)) continue;
            Blocks shared(required_blocks(m, width)), scratch(shared.size());
            auto input = original;
            const auto cache = quantize_once(input, m, width, shared, backend);
            CHECK(cache);
            const auto snapshot = shared;
            std::fill(input.begin(), input.end(), nan_value);
            for (std::size_t e = 0; e < experts; ++e) {
                const auto weights = make_weights(rows * cache.blocks_per_token(), rng);
                const auto fresh = quantize_once(original, m, width, scratch, backend);
                CHECK(fresh);
                Floats reused(m * rows), baseline(m * rows);
                CHECK(cache.apply_expert(weights, rows, reused));
                CHECK(fresh.apply_expert(weights, rows, baseline));
                CHECK(std::memcmp(reused.data(), baseline.data(), reused.size() * sizeof(float)) == 0);
                const auto bytes = shared.size() * sizeof(BlockQ8_32);
                CHECK(std::memcmp(shared.data(), scratch.data(), bytes) == 0);
                CHECK(std::memcmp(shared.data(), snapshot.data(), bytes) == 0);
            }
        }
    }
}

void routing() {
    constexpr std::size_t m = 8, width = 67, rows = 5;
    std::mt19937 rng(5412);
    Blocks storage(required_blocks(m, width));
    const auto cache = quantize_once(make_input(m * width, rng), m, width, storage);
    CHECK(cache && !cache.subbatch(8) && !cache.subbatch(huge));
    CHECK(!cache.subbatch(0, 0) && !cache.subbatch(1, huge) && !cache.subbatch(7, 2));
    CHECK(!Q8Cache{}.subbatch(0));

    for (std::size_t first = 0; first < m; ++first) {
        const auto weights = make_weights(rows * cache.blocks_per_token(), rng);
        Floats full(m * rows);
        CHECK(cache.apply_expert(weights, rows, full));
        for (std::size_t count = 1; count <= m - first; ++count) {
            const auto view = cache.subbatch(first, count);
            CHECK(view.tokens() == count && view.width() == width);
            CHECK(view.backend() == cache.backend());
            CHECK(view.blocks().data() == cache.token(first).data());
            CHECK(view.subbatch(count - 1).blocks().data() == cache.token(first + count - 1).data());
            Floats selected_rows(count * rows);
            CHECK(view.apply_expert(weights, rows, selected_rows));
            CHECK(std::memcmp(selected_rows.data(), full.data() + first * rows,
                              selected_rows.size() * sizeof(float)) == 0);
        }
    }
}

void concurrent() {
    constexpr std::size_t m = 8, width = 257, rows = 11, experts = 4;
    std::mt19937 rng(345);
    Blocks storage(required_blocks(m, width));
    const auto cache = quantize_once(make_input(m * width, rng), m, width, storage);
    CHECK(cache);
    const auto before = storage;
    std::array<std::thread, experts> workers;
    for (auto& worker : workers) {
        const auto weights = make_weights(rows * cache.blocks_per_token(), rng);
        Floats expected(m * rows);
        CHECK(cache.apply_expert(weights, rows, expected));
        worker = std::thread([cache, weights, expected] {
            Floats result(expected.size());
            for (int round = 0; round < 100; ++round) {
                CHECK(cache.apply_expert(weights, rows, result));
                CHECK(result == expected);
            }
        });
    }
    for (auto& worker : workers) worker.join();
    CHECK(std::memcmp(storage.data(), before.data(), before.size() * sizeof(BlockQ8_32)) == 0);
}

}  // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"dispatch", dispatch}, {"validation", validation}, {"rounding", rounding},
        {"extremes", extremes}, {"tails", tails}, {"quant_parity", quant_parity},
        {"codebook", codebook}, {"dot_parity", dot_parity}, {"reuse", reuse},
        {"routing", routing}, {"concurrent", concurrent},
    };
    if (argc == 3) CHECK(std::string_view(argv[2]) == selected());
    bool ran = false;
    for (const auto& test : tests) {
        if (argc == 1 || test.name == argv[1] || std::string_view(argv[1]) == "all") {
            test.run();
            ran = true;
        }
    }
    return ran ? 0 : 1;
}
