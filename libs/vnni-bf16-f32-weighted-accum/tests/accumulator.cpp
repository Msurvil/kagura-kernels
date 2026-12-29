#include "test.hpp"

#include <bit>
#include <limits>
#include <vector>

namespace {

using namespace vnni;
using Word = std::uint16_t;
using Bits = std::uint32_t;

template<class T>
struct Format {
    T (*encode)(float) noexcept;
    Status (*run)(Shape, std::span<const T>, std::span<const float>,
                  std::span<float>, Backend) noexcept;
};

constexpr Format<Word> bf{encode_bf16, accumulate_bf16};
constexpr Format<Word> fp{encode_fp16, accumulate_fp16};
constexpr Format<float> full{[](float x) noexcept { return x; }, accumulate_f32};

void check_output(std::span<const float> got, std::span<const float> expected) {
    CHECK(got.size() == expected.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK_BITS(std::bit_cast<Bits>(got[i]), std::bit_cast<Bits>(expected[i]), i);
    }
}

template<class T>
void all_shapes(Format<T> f) {
    Bits state = 0xce175ea1u;
    auto random = [&] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    for (std::size_t m = 1; m <= 8; ++m) {
        for (std::size_t k = 6; k <= 8; ++k) {
            const std::size_t count = m * k * hidden_size;
            std::vector<T> storage(count + 1);
            std::vector<float> w_storage(m * k + 1);
            const auto experts = std::span(storage).subspan(1);
            const auto weights = std::span(w_storage).subspan(1);
            std::vector<float> initial(m * hidden_size + 2, -42.5f);
            std::vector<float> sums(m * hidden_size);
            for (std::size_t i = 1; i <= sums.size(); ++i) {
                initial[i] = static_cast<float>(static_cast<int>(random() % 257u) - 128) / 16.0f;
            }
            // Generate exact inputs in all three formats. Reference order is
            // expert-major, with a forced FP32 rounding after each operation.
            for (std::size_t e = 0; e < weights.size(); ++e) {
                weights[e] = std::bit_cast<float>((random() & 0x807fffffu) | 0x3f000000u);
                for (std::size_t h = 0; h < hidden_size; ++h) {
                    const float x = static_cast<float>(static_cast<int>(random() % 511u) - 255) / 64.0f;
                    experts[e * hidden_size + h] = f.encode(x);
                    auto& sum = sums[(e / k) * hidden_size + h];
                    const volatile float product = weights[e] * x;
                    const volatile float next = sum + product;
                    sum = next;
                }
            }
            for (const auto backend : test::backends) {
                if (!available(backend)) continue;
                auto out = initial;
                auto expected = initial;
                for (int call = 0; call < 3; ++call) {
                    for (std::size_t i = 0; i < sums.size(); ++i) expected[i + 1] += sums[i];
                    CHECK(f.run({m, k}, experts, weights, std::span(out).subspan(1, sums.size()),
                                backend) == Status::ok);
                    check_output(out, expected); // Includes both guards.
                }
            }
        }
    }
}

template<class T>
void summation_order(Format<T> f) {
    std::vector<T> experts(6 * hidden_size, f.encode(0.0f));
    std::array<float, 6> w{0x1p24f, 1.0f, -0x1p24f, -0x1.01fffep0f, 0x1.fffffcp-1f, 1.0f};
    // (2^24 + 1) - 2^24 = 0. Reordering gives 1, seeding with out loses out.
    experts[0] = experts[hidden_size] = experts[2 * hidden_size] = f.encode(1.0f);
    // A rounded product cancels exactly. A fused multiply-add leaves a residue.
    experts[3 * hidden_size + 1] = f.encode(1.0f);
    experts[4 * hidden_size + 1] = f.encode(0x1.02p0f);
    experts[5 * hidden_size + 2] = f.encode(-2.0f);
    for (const auto backend : test::backends) {
        if (!available(backend)) continue;
        std::vector<float> out(hidden_size);
        out[0] = 1.0f;
        CHECK(f.run({1, 6}, experts, w, out, backend) == Status::ok);
        CHECK(out[0] == 1.0f);
        CHECK_BITS(std::bit_cast<Bits>(out[1]), 0, 1);
        CHECK(out[2] == -2.0f);
    }
}

template<class T>
void range_limits(Format<T> f) {
    constexpr float largest = std::numeric_limits<float>::max();
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    constexpr float inf = std::numeric_limits<float>::infinity();
    std::array<float, 6> w{largest, largest, tiny, -tiny, 1.0f, 1.0f};
    std::vector<T> x(6 * hidden_size, f.encode(0.0f));
    x[0] = f.encode(2.0f);                  // Overflow in the product.
    x[1] = f.encode(-2.0f);
    x[2] = x[hidden_size + 2] = f.encode(1.0f); // Overflow in the sum.
    x[3] = f.encode(1.0f);
    x[hidden_size + 3] = f.encode(-1.0f);
    x[4] = f.encode(1.0f);                  // Overflow when adding to out.
    x[2 * hidden_size + 5] = f.encode(0.5f);
    x[2 * hidden_size + 6] = f.encode(1.5f);
    x[2 * hidden_size + 7] = f.encode(2.5f);
    x[3 * hidden_size + 8] = f.encode(1.5f);
    for (const auto backend : test::backends) {
        if (!available(backend)) continue;
        std::vector<float> out(hidden_size);
        out[4] = largest;
        CHECK(f.run({1, 6}, x, w, out, backend) == Status::ok);
        CHECK(out[0] == inf && out[1] == -inf && out[2] == inf && out[4] == inf);
        CHECK_BITS(std::bit_cast<Bits>(out[3]), 0, 3);
        CHECK_BITS(std::bit_cast<Bits>(out[5]), 0, 5);
        CHECK_BITS(std::bit_cast<Bits>(out[6]), 2, 6);
        CHECK_BITS(std::bit_cast<Bits>(out[7]), 2, 7);
        CHECK_BITS(std::bit_cast<Bits>(out[8]), 0x80000002u, 8);
    }
}

template<class T>
void exceptional(Format<T> f, float tiny) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::bit_cast<float>(0xffa07001u);
    std::vector<T> experts(6 * hidden_size, f.encode(0.0f));
    std::array<float, 6> w{1.0f, -1.0f, 0.0f, 0.5f, 1.0f, 1.0f};
    experts[0] = f.encode(inf);
    experts[hidden_size + 1] = f.encode(inf);
    experts[2] = experts[hidden_size + 2] = f.encode(inf);
    experts[2 * hidden_size + 3] = f.encode(-inf);
    experts[4] = f.encode(nan);
    experts[5] = f.encode(-0.0f);
    experts[6] = f.encode(tiny);
    experts[hidden_size + 7] = f.encode(tiny);
    experts[3 * hidden_size + 8] = f.encode(tiny);
    experts.back() = f.encode(0.75f);

    for (const auto backend : test::backends) {
        if (!available(backend)) continue;
        std::vector<float> out(hidden_size);
        out[4] = std::bit_cast<float>(0x7fc0ffffu);
        out[5] = -0.0f;
        out[9] = nan;
        CHECK(f.run({1, 6}, experts, w, out, backend) == Status::ok);
        CHECK(out[0] == inf && out[1] == -inf);
        for (const auto i : {2, 3, 4, 9}) {
            CHECK_BITS(std::bit_cast<Bits>(out[i]), 0x7fc00000u, i);
        }
        CHECK_BITS(std::bit_cast<Bits>(out[5]), 0, 5);
        CHECK(out[6] == tiny && out[7] == -tiny);
        CHECK_BITS(std::bit_cast<Bits>(out[8]), std::bit_cast<Bits>(tiny * 0.5f), 8);
        CHECK(out.back() == 0.75f);

        auto nan_weight = w;
        nan_weight.back() = nan;
        CHECK(f.run({1, 6}, experts, nan_weight, out, backend) == Status::ok);
        for (std::size_t i = 0; i < out.size(); ++i) {
            CHECK_BITS(std::bit_cast<Bits>(out[i]), 0x7fc00000u, i);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto name = test::name(argc, argv);
    if (name == "bf16_all_shapes") all_shapes(bf);
    else if (name == "fp16_all_shapes") all_shapes(fp);
    else if (name == "f32_all_shapes") all_shapes(full);
    else if (name == "summation_order") {
        summation_order(bf);
        summation_order(fp);
        summation_order(full);
    } else if (name == "exceptional_values") {
        exceptional(bf, 0x1p-133f);
        exceptional(fp, 0x1p-24f);
        exceptional(full, std::numeric_limits<float>::denorm_min());
    } else if (name == "fp32_range_limits") {
        range_limits(bf);
        range_limits(fp);
        range_limits(full);
    } else return 2;
}
