#include "support.hpp"
#include "prefill/rows.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace test {

template<class T>
T pattern(std::size_t i) {
    if constexpr (std::is_same_v<T, float>) {
        constexpr std::uint32_t words[]{0x80000000u, 0x7fc12345u, 0xff800000u, 1u};
        const auto bits = i < 4 ? words[i] : static_cast<std::uint32_t>(i * 837791u);
        return std::bit_cast<float>(bits);
    } else {
        return {static_cast<std::uint16_t>(0x7f81u + i * 131u)};
    }
}

template<class T>
void permutation() {
    test::Fixture f({17, 8, 3});
    for (std::size_t i = 0; i < f.ids.size(); ++i) {
        f.ids[i] = static_cast<std::uint16_t>(((i * 7) ^ (i / 2)) % 8);
    }
    const auto b = f.run();
    constexpr std::size_t width = 37;
    std::vector<T> tokens(f.shape.tokens * width);
    std::vector<T> grouped(f.shape.routes() * width);
    std::vector<T> slots(grouped.size()), original(grouped.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = test::pattern<T>(i);
    }
    for (std::size_t i = 0; i < original.size(); ++i) {
        original[i] = test::pattern<T>(i);
    }

    for (const auto kernel : {prefill::Kernel::scalar, prefill::Kernel::automatic}) {
        CHECK(prefill::gather(b, width, tokens, grouped, kernel) == prefill::Status::ok);
        for (std::size_t p = 0; p < f.shape.routes(); ++p) {
            CHECK(std::memcmp(&grouped[p * width], &tokens[b.token_indices[p] * width],
                              width * sizeof(T)) == 0);
        }
        CHECK(prefill::restore_slots(b, width, grouped, slots, kernel) == prefill::Status::ok);
        for (std::size_t i = 0; i < f.shape.routes(); ++i) {
            CHECK(std::memcmp(&slots[i * width], &tokens[i / f.shape.top_k * width],
                              width * sizeof(T)) == 0);
        }

        // Independently permute distinct slot rows by sorting the route IDs.
        std::vector<std::size_t> order(f.shape.routes());
        for (std::size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto c) {
            return f.ids[a] < f.ids[c];
        });
        for (std::size_t p = 0; p < order.size(); ++p) {
            std::memcpy(&grouped[p * width], &original[order[p] * width], width * sizeof(T));
        }
        CHECK(prefill::restore_slots(b, width, grouped, slots, kernel) == prefill::Status::ok);
        CHECK(std::memcmp(slots.data(), original.data(), original.size() * sizeof(T)) == 0);
    }
}

} // namespace test

int main() {
    test::permutation<float>();
    test::permutation<prefill::BFloat16>();

    test::Fixture f({127, 16, 1});
    for (std::size_t i = 0; i < f.ids.size(); ++i) {
        f.ids[i] = static_cast<std::uint16_t>(i % 16);
    }
    const auto b = f.run();
    std::vector<float> input(f.shape.tokens * 32), grouped(input.size()), output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i) - 27.5f;
    }
    CHECK(prefill::gather(b, 32, input, grouped) == prefill::Status::ok);
    CHECK(prefill::scatter_add(b, 32, grouped, output) == prefill::Status::ok);
    CHECK(input == output);
}
