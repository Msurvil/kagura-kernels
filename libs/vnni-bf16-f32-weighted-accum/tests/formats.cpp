#include "test.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <vector>

namespace {

using namespace vnni;
using Word = std::uint16_t;
using Bits = std::uint32_t;

static_assert(encode_fp16(1.0f) == 0x3c00);
static_assert(decode_fp16(1) == 0x1p-24f);
static_assert(encode_fp16(0x1p-25f) == 0);
static_assert(encode_bf16(1.0f) == 0x3f80);
static_assert(std::bit_cast<Bits>(decode_bf16(1)) == 0x10000u);

struct Format {
    int fraction_bits;
    int bias;
    unsigned infinity;
    decltype(&bf16_to_f32) widen;
    decltype(&f32_to_bf16) narrow;
    decltype(&decode_bf16) decode;
    decltype(&encode_bf16) encode;

    // Independent real-valued oracle. Treat the infinity code as a finite
    // successor of max-finite solely to locate the overflow midpoint.
    double positive(unsigned code) const {
        const int exp = static_cast<int>(code >> fraction_bits);
        const unsigned unit = 1u << fraction_bits;
        const unsigned frac = code % unit;
        return std::ldexp(static_cast<double>(exp == 0 ? frac : frac + unit),
                          std::max(exp, 1) - bias - fraction_bits);
    }

    Bits expanded(unsigned code) const {
        const unsigned mag = code & 0x7fffu;
        const unsigned sign = (code & 0x8000u) << 16;
        if (mag >= infinity) {
            unsigned payload = (mag - infinity) << (23 - fraction_bits);
            if (payload && fraction_bits == 10) {
                payload |= 0x400000u;
            }
            return sign | 0x7f800000u | payload;
        }
        return sign | std::bit_cast<Bits>(static_cast<float>(positive(mag)));
    }
};

constexpr Format bf{7, 127, 0x7f80u, bf16_to_f32, f32_to_bf16, decode_bf16, encode_bf16};
constexpr Format fp{10, 15, 0x7c00u, fp16_to_f32, f32_to_fp16, decode_fp16, encode_fp16};

void exhaustive(Format f) {
    std::vector<Word> words(65536);
    std::vector<float> wide(words.size());
    std::vector<Word> back(words.size());
    for (unsigned i = 0; i < words.size(); ++i) {
        words[i] = static_cast<Word>(i);
        CHECK_BITS(std::bit_cast<Bits>(f.decode(words[i])), f.expanded(i), i);
    }
    for (auto backend : test::backends) {
        if (!available(backend)) continue;
        CHECK(f.widen(words, wide, backend) == Status::ok);
        CHECK(f.narrow(wide, back, backend) == Status::ok);
        for (unsigned i = 0; i < words.size(); ++i) {
            CHECK_BITS(std::bit_cast<Bits>(wide[i]), f.expanded(i), i);
            const bool nan = (i & 0x7fffu) > f.infinity;
            const unsigned quiet = nan ? 1u << (f.fraction_bits - 1) : 0u;
            CHECK_BITS(back[i], i | quiet, i);
        }
    }
}

void check_narrow(Format f, const std::vector<float>& input, const std::vector<Word>& expected) {
    std::vector<Word> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        CHECK_BITS(f.encode(input[i]), expected[i], i);
    }
    for (auto backend : test::backends) {
        if (!available(backend)) continue;
        CHECK(f.narrow(input, output, backend) == Status::ok);
        for (std::size_t i = 0; i < input.size(); ++i) {
            CHECK_BITS(output[i], expected[i], i);
        }
    }
}

void midpoints(Format f) {
    std::vector<float> input;
    std::vector<Word> expected;
    for (unsigned sign : {0u, 0x8000u}) {
        for (unsigned i = 0; i < f.infinity; ++i) {
            const auto middle = static_cast<float>((f.positive(i) + f.positive(i + 1)) * 0.5);
            const auto bits = std::bit_cast<Bits>(middle) | (sign << 16);
            for (unsigned j = 0; j < 3; ++j) {
                input.push_back(std::bit_cast<float>(bits - 1u + j));
                const bool up = j == 2 || (j == 1 && (i & 1u));
                expected.push_back(static_cast<Word>(sign | (i + up)));
            }
        }
    }
    check_narrow(f, input, expected);
}

void random_binary32(Format f) {
    std::vector<double> grid;
    for (unsigned i = 0; i <= f.infinity; ++i) grid.push_back(f.positive(i));
    std::vector<float> input;
    std::vector<Word> expected;
    auto append = [&](Bits bits) {
        input.push_back(std::bit_cast<float>(bits));
        const auto sign = (bits >> 16) & 0x8000u;
        const auto mag = bits & 0x7fffffffu;
        unsigned code = f.infinity;
        if (mag > 0x7f800000u) {
            code |= (mag & 0x7fffffu) >> (23 - f.fraction_bits);
            code |= 1u << (f.fraction_bits - 1);
        } else {
            const double x = std::bit_cast<float>(mag);
            const auto upper = std::lower_bound(grid.begin(), grid.end(), x);
            if (upper != grid.end()) {
                code = static_cast<unsigned>(upper - grid.begin());
                if (code > 0) {
                    const auto left = x - grid[code - 1];
                    const auto right = grid[code] - x;
                    if (left < right || (left == right && (code & 1u))) --code;
                }
            }
        }
        expected.push_back(static_cast<Word>(sign | code));
    };
    for (unsigned sign : {0u, 0x80000000u}) {
        for (unsigned mag : {0u, 1u, 0x007fffffu, 0x00800000u, 0x7f7fffffu, 0x7f800000u,
                             0x7f800001u, 0x7fbfffffu, 0x7fc00000u, 0x7fffffffu}) {
            append(sign | mag);
        }
    }
    Bits state = 0xa51e9d61u;
    for (unsigned i = 0; i < 250003; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        append(state);
    }
    check_narrow(f, input, expected);
}

void tails(Format f) {
    for (auto backend : test::backends) {
        if (!available(backend)) continue;
        CHECK(f.narrow({}, {}, backend) == Status::ok);
        CHECK(f.widen({}, {}, backend) == Status::ok);
        for (std::size_t n = 1; n <= 79; ++n) {
            // End the inputs exactly at the allocation boundary for ASan.
            std::vector<float> src(n + 1);
            std::vector<Word> words(n + 2, 0xabcd);
            std::vector<float> dst(n + 2, -123.0f);
            for (unsigned i = 1; i <= n; ++i) {
                src[i] = std::bit_cast<float>(0x387fffffu + 0x191211u * i);
            }
            CHECK(f.narrow(std::span(src).subspan(1), std::span(words).subspan(1, n), backend)
                  == Status::ok);
            CHECK(words.front() == 0xabcd && words.back() == 0xabcd);
            words.pop_back();
            const std::vector<Word> exact(words.begin(), words.end());
            CHECK(f.widen(std::span(exact).subspan(1), std::span(dst).subspan(1, n), backend)
                  == Status::ok);
            CHECK(dst.front() == -123.0f && dst.back() == -123.0f);
            for (std::size_t i = 1; i <= n; ++i) {
                CHECK_BITS(words[i], f.encode(src[i]), i);
                CHECK_BITS(std::bit_cast<Bits>(dst[i]), f.expanded(words[i]), i);
            }
        }
    }
}

void rounding_modes() {
    const int saved = std::fegetround();
    for (const auto f : {bf, fp}) {
        const float unit = std::ldexp(1.0f, -f.fraction_bits);
        std::vector<float> src(35);
        std::vector<Word> expected;
        for (std::size_t i = 0; i < src.size(); ++i) {
            src[i] = 1.0f + (static_cast<float>(i) + 0.5f) * unit;
            expected.push_back(static_cast<Word>((f.bias << f.fraction_bits) + i + (i & 1u)));
        }
        for (int mode : {FE_DOWNWARD, FE_TOWARDZERO, FE_UPWARD, FE_TONEAREST}) {
            CHECK(std::fesetround(mode) == 0);
            check_narrow(f, src, expected);
            CHECK(std::fegetround() == mode);
        }
    }
    CHECK(std::fesetround(saved) == 0);
}

} // namespace

int main(int argc, char** argv) {
    const auto name = test::name(argc, argv);
    if (name == "bf16_exhaustive") exhaustive(bf);
    else if (name == "fp16_exhaustive") exhaustive(fp);
    else if (name == "bf16_midpoints") midpoints(bf);
    else if (name == "fp16_midpoints") midpoints(fp);
    else if (name == "random_binary32") { random_binary32(bf); random_binary32(fp); }
    else if (name == "conversion_tails") { tails(bf); tails(fp); }
    else if (name == "rounding_modes") rounding_modes();
    else return 2;
}
